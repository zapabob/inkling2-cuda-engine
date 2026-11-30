#include "inkling2/ampere_gemm.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <cstddef>
#include <cstdint>

namespace inkling2::kernels {
namespace {

using namespace nvcuda;

// Stock GeForce caps FP32-accumulate Tensor Cores at half rate, while
// FP16-accumulate runs at full rate. Periodic promotion keeps the FP16 partial
// sums from drifting over long K dimensions without giving up that rate.
constexpr int kBlockM = 64;
constexpr int kBlockN = 64;
constexpr int kBlockK = 32;
constexpr int kWarpM = 32;
constexpr int kWarpN = 16;
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
constexpr int kNumStages = 3;
constexpr int kSmemPad = 16;
constexpr int kSmemAStride = kBlockK + kSmemPad;  // 48 halfs
constexpr int kSmemBStride = kBlockN + kSmemPad;  // 80 halfs
constexpr int kThreads = 256;
constexpr int kPromoteIntervalTiles = 4;  // Promote every 128 K elements.

__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
#endif
}

__global__ void __launch_bounds__(kThreads, 2) gemm_fp16acc_promoted_kernel_sm86(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    float* __restrict__ c,
    int m,
    int n,
    int k) {
    __shared__ alignas(16) __half smem_a[kNumStages][kBlockM][kSmemAStride];
    __shared__ alignas(16) __half smem_b[kNumStages][kBlockK][kSmemBStride];

    const int block_row = static_cast<int>(blockIdx.y) * kBlockM;
    const int block_col = static_cast<int>(blockIdx.x) * kBlockN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int warp_row = (warp_id / 4) * kWarpM;
    const int warp_col = (warp_id % 4) * kWarpN;

    const int a_row = tid / 4;
    const int a_col = (tid % 4) * 8;
    const int b_row = tid / 8;
    const int b_col = (tid % 8) * 8;

    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, __half> acc_f16[2];
    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> acc_f32[2];
    wmma::fill_fragment(acc_f16[0], __float2half(0.0f));
    wmma::fill_fragment(acc_f16[1], __float2half(0.0f));
    wmma::fill_fragment(acc_f32[0], 0.0f);
    wmma::fill_fragment(acc_f32[1], 0.0f);

    const int num_k_tiles = k / kBlockK;

    auto issue_tile = [&](int k_tile_idx, int stage) {
        const int k_offset = k_tile_idx * kBlockK;
        cp_async_cg_16b(&smem_a[stage][a_row][a_col],
                        a + (static_cast<size_t>(block_row + a_row) * static_cast<size_t>(k)) +
                                static_cast<size_t>(k_offset + a_col));
        cp_async_cg_16b(&smem_b[stage][b_row][b_col],
                        b + (static_cast<size_t>(k_offset + b_row) * static_cast<size_t>(n)) +
                                static_cast<size_t>(block_col + b_col));
        cp_async_commit();
    };

    const int prefetch_tiles = (num_k_tiles < (kNumStages - 1)) ? num_k_tiles : (kNumStages - 1);
    for (int t = 0; t < prefetch_tiles; ++t) {
        issue_tile(t, t);
    }

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int next_tile = k_tile + (kNumStages - 1);
        if (next_tile < num_k_tiles) {
            issue_tile(next_tile, next_tile % kNumStages);
        }

        if (next_tile < num_k_tiles) {
            cp_async_wait<kNumStages - 2>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int stage = k_tile % kNumStages;

#pragma unroll
        for (int k_sub = 0; k_sub < kBlockK; k_sub += kWmmaK) {
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> frag_a0;
            wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> frag_a1;
            wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> frag_b;

            wmma::load_matrix_sync(frag_a0, &smem_a[stage][warp_row][k_sub], kSmemAStride);
            wmma::load_matrix_sync(frag_a1, &smem_a[stage][warp_row + kWmmaM][k_sub], kSmemAStride);
            wmma::load_matrix_sync(frag_b, &smem_b[stage][k_sub][warp_col], kSmemBStride);

            wmma::mma_sync(acc_f16[0], frag_a0, frag_b, acc_f16[0]);
            wmma::mma_sync(acc_f16[1], frag_a1, frag_b, acc_f16[1]);
        }

        if (((k_tile + 1) % kPromoteIntervalTiles) == 0 || (k_tile + 1) == num_k_tiles) {
#pragma unroll
            for (int e = 0; e < acc_f16[0].num_elements; ++e) {
                acc_f32[0].x[e] += __half2float(acc_f16[0].x[e]);
                acc_f32[1].x[e] += __half2float(acc_f16[1].x[e]);
                acc_f16[0].x[e] = __float2half(0.0f);
                acc_f16[1].x[e] = __float2half(0.0f);
            }
        }

        __syncthreads();
    }

    float* c_out0 = c + (static_cast<size_t>(block_row + warp_row) * static_cast<size_t>(n)) +
                    static_cast<size_t>(block_col + warp_col);
    float* c_out1 = c + (static_cast<size_t>(block_row + warp_row + kWmmaM) * static_cast<size_t>(n)) +
                    static_cast<size_t>(block_col + warp_col);
    wmma::store_matrix_sync(c_out0, acc_f32[0], n, wmma::mem_row_major);
    wmma::store_matrix_sync(c_out1, acc_f32[1], n, wmma::mem_row_major);
}

}  // namespace

cudaError_t launch_gemm_fp16acc_promoted_sm86(const __half* A,
                                              const __half* B,
                                              float* C,
                                              int M, int N, int K,
                                              cudaStream_t stream) {
    if (A == nullptr || B == nullptr || C == nullptr) return cudaErrorInvalidValue;
    if (M <= 0 || N <= 0 || K <= 0 || (M % kBlockM) != 0 || (N % kBlockN) != 0 ||
        (K % kBlockK) != 0) {
        return cudaErrorInvalidValue;
    }

    const dim3 grid(static_cast<unsigned int>(N / kBlockN),
                    static_cast<unsigned int>(M / kBlockM), 1U);
    const dim3 block(static_cast<unsigned int>(kThreads), 1U, 1U);
    // Discard any earlier runtime error so the result describes this launch only.
    (void)cudaGetLastError();
    gemm_fp16acc_promoted_kernel_sm86<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
    return cudaGetLastError();
}

}  // namespace inkling2::kernels


