#include "inkling2/cuda_kernels.cuh"
#include "inkling2/strata_sk_codec.hpp"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace inkling2::kernels {

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float decode_ue4m3(uint8_t b) {
    // Unsigned E4M3fn (bias = 7): sign bit stripped in NVFP4 block scale
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 0) {
        return ldexpf(static_cast<float>(man), -9);  // subnormal: man * 2^-9
    }
    return ldexpf(static_cast<float>(8u + man), static_cast<int>(exp) - 10);
}

__device__ __forceinline__ float decode_e2m1(uint8_t code) {
    // E2M1 magnitudes used by NVFP4; sign is bit 3.
    constexpr float magnitudes[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float value = magnitudes[code & 0x07u];
    return (code & 0x08u) ? -value : value;
}

// ============================================================================
// 1. Blackwell sm_120a Native BF16 Tensor Core GEMM (64x64x32 SMEM + 2D Swizzle)
// ============================================================================

__device__ __forceinline__ void swizzle_cta_2d(int grid_m, int grid_n, int group_m, int& tile_m, int& tile_n) {
    const int linear_id = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int group_size = group_m * grid_n;
    const int group_id = linear_id / group_size;
    const int first_tile_m = group_id * group_m;
    const int active_group_m = (grid_m - first_tile_m < group_m) ? (grid_m - first_tile_m) : group_m;
    tile_m = first_tile_m + ((linear_id % group_size) % active_group_m);
    tile_n = (linear_id % group_size) / active_group_m;
}

__device__ __forceinline__ void ik_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}

__device__ __forceinline__ void ik_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int kPending>
__device__ __forceinline__ void ik_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(kPending) : "memory");
#endif
}

__global__ void __launch_bounds__(256, 2)
kernel_gemm_bf16_tc_sm120(const __nv_bfloat16* __restrict__ A,
                          const __nv_bfloat16* __restrict__ B,
                          float* __restrict__ C,
                          int M, int N, int K) {
    // 64x64x32 CTA tile, 2-stage cp.async pipeline, 8 warps (2x4 grid -> 2x2 m16n8k16 outer product)
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kBK = 32;
    constexpr int kStride = kBK + 8;  // 40 bf16s (80 bytes, 16B aligned)

    __shared__ alignas(16) __nv_bfloat16 smem_a[2][kBM][kStride];
    __shared__ alignas(16) __nv_bfloat16 smem_b[2][kBN][kStride];

    const int grid_m = (M + kBM - 1) / kBM;
    const int grid_n = (N + kBN - 1) / kBN;
    int tile_m = 0, tile_n = 0;
    swizzle_cta_2d(grid_m, grid_n, 4, tile_m, tile_n);

    const int cta_row = tile_m * kBM;
    const int cta_col = tile_n * kBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = (warp_id / 4) * 32;
    const int warp_n = (warp_id % 4) * 16;

    const int group_id = lane_id >> 2;
    const int thread_in_group = lane_id & 3;

    float d[2][2][4];
    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        #pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
            d[wi][wj][0] = 0.0f; d[wi][wj][1] = 0.0f; d[wi][wj][2] = 0.0f; d[wi][wj][3] = 0.0f;
        }
    }

    const int ld_row = tid / 4;
    const int ld_col = (tid % 4) * 8;
    const int num_k_tiles = (K + kBK - 1) / kBK;

    auto issue_tile = [&](int k_tile, int stage) {
        const int g_a_row = cta_row + ld_row;
        const int g_b_row = cta_col + ld_row;
        const int g_k = k_tile * kBK + ld_col;

        if (g_a_row < M && (K % 8 == 0) && (g_k + 7) < K) {
            ik_cp_async_cg_16b(&smem_a[stage][ld_row][ld_col], A + static_cast<size_t>(g_a_row) * K + g_k);
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                smem_a[stage][ld_row][ld_col + e] =
                    (g_a_row < M && (g_k + e) < K) ? A[static_cast<size_t>(g_a_row) * K + g_k + e]
                                                    : __float2bfloat16(0.0f);
            }
        }
        if (g_b_row < N && (K % 8 == 0) && (g_k + 7) < K) {
            ik_cp_async_cg_16b(&smem_b[stage][ld_row][ld_col], B + static_cast<size_t>(g_b_row) * K + g_k);
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                smem_b[stage][ld_row][ld_col + e] =
                    (g_b_row < N && (g_k + e) < K) ? B[static_cast<size_t>(g_b_row) * K + g_k + e]
                                                    : __float2bfloat16(0.0f);
            }
        }
        ik_cp_async_commit();
    };

    if (num_k_tiles > 0) issue_tile(0, 0);

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int stage = k_tile & 1;
        if (k_tile + 1 < num_k_tiles) {
            issue_tile(k_tile + 1, (k_tile + 1) & 1);
            ik_cp_async_wait<1>();
        } else {
            ik_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_sub = 0; k_sub < kBK; k_sub += 16) {
            const int k_lo = k_sub + thread_in_group * 2;
            const int k_hi = k_lo + 8;

            uint32_t a_reg[2][4];
            uint32_t b_reg[2][2];

            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int r0 = warp_m + wi * 16 + group_id;
                const int r1 = r0 + 8;
                a_reg[wi][0] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r0][k_lo]);
                a_reg[wi][1] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r1][k_lo]);
                a_reg[wi][2] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r0][k_hi]);
                a_reg[wi][3] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r1][k_hi]);
            }
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                const int bn = warp_n + wj * 8 + group_id;
                b_reg[wj][0] = *reinterpret_cast<const uint32_t*>(&smem_b[stage][bn][k_lo]);
                b_reg[wj][1] = *reinterpret_cast<const uint32_t*>(&smem_b[stage][bn][k_hi]);
            }

            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                #pragma unroll
                for (int wj = 0; wj < 2; ++wj) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d[wi][wj][0]), "+f"(d[wi][wj][1]), "+f"(d[wi][wj][2]), "+f"(d[wi][wj][3])
                        : "r"(a_reg[wi][0]), "r"(a_reg[wi][1]), "r"(a_reg[wi][2]), "r"(a_reg[wi][3]),
                          "r"(b_reg[wj][0]), "r"(b_reg[wj][1]));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        const int c_row0 = cta_row + warp_m + wi * 16 + group_id;
        const int c_row1 = c_row0 + 8;
        #pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
            const int c_col0 = cta_col + warp_n + wj * 8 + thread_in_group * 2;
            const int c_col1 = c_col0 + 1;
            if (c_row0 < M && c_col0 < N) C[static_cast<size_t>(c_row0) * N + c_col0] = d[wi][wj][0];
            if (c_row0 < M && c_col1 < N) C[static_cast<size_t>(c_row0) * N + c_col1] = d[wi][wj][1];
            if (c_row1 < M && c_col0 < N) C[static_cast<size_t>(c_row1) * N + c_col0] = d[wi][wj][2];
            if (c_row1 < M && c_col1 < N) C[static_cast<size_t>(c_row1) * N + c_col1] = d[wi][wj][3];
        }
    }
}

// ============================================================================
// 2. Blackwell sm_120a Native INT8 Tensor Core GEMM (64x64x64 2-Stage cp.async)
// ============================================================================

__global__ void __launch_bounds__(256, 2)
kernel_gemm_q8_row_tc_sm120(const int8_t* __restrict__ A,
                            const float* __restrict__ a_scale,
                            const int8_t* __restrict__ B,
                            const float* __restrict__ b_scale,
                            float* __restrict__ C,
                            int M, int N, int K) {
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kBK = 64;
    constexpr int kStride = kBK + 16;  // 80 bytes

    __shared__ alignas(16) int8_t smem_a[2][kBM][kStride];
    __shared__ alignas(16) int8_t smem_b[2][kBN][kStride];

    const int grid_m = (M + kBM - 1) / kBM;
    const int grid_n = (N + kBN - 1) / kBN;
    int tile_m = 0, tile_n = 0;
    swizzle_cta_2d(grid_m, grid_n, 4, tile_m, tile_n);

    const int cta_row = tile_m * kBM;
    const int cta_col = tile_n * kBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = (warp_id / 4) * 32;
    const int warp_n = (warp_id % 4) * 16;

    const int group_id = lane_id >> 2;
    const int thread_in_group = lane_id & 3;

    int32_t d[2][2][4];
    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        #pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
            d[wi][wj][0] = 0; d[wi][wj][1] = 0; d[wi][wj][2] = 0; d[wi][wj][3] = 0;
        }
    }

    const int ld_row = tid / 4;
    const int ld_col = (tid % 4) * 16;
    const int num_k_tiles = (K + kBK - 1) / kBK;

    auto issue_tile = [&](int k_tile, int stage) {
        const int g_a_row = cta_row + ld_row;
        const int g_b_row = cta_col + ld_row;
        const int g_k = k_tile * kBK + ld_col;

        if (g_a_row < M && (K % 16 == 0) && (g_k + 15) < K) {
            ik_cp_async_cg_16b(&smem_a[stage][ld_row][ld_col], A + static_cast<size_t>(g_a_row) * K + g_k);
        } else {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                smem_a[stage][ld_row][ld_col + e] =
                    (g_a_row < M && (g_k + e) < K) ? A[static_cast<size_t>(g_a_row) * K + g_k + e] : 0;
            }
        }
        if (g_b_row < N && (K % 16 == 0) && (g_k + 15) < K) {
            ik_cp_async_cg_16b(&smem_b[stage][ld_row][ld_col], B + static_cast<size_t>(g_b_row) * K + g_k);
        } else {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                smem_b[stage][ld_row][ld_col + e] =
                    (g_b_row < N && (g_k + e) < K) ? B[static_cast<size_t>(g_b_row) * K + g_k + e] : 0;
            }
        }
        ik_cp_async_commit();
    };

    if (num_k_tiles > 0) issue_tile(0, 0);

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int stage = k_tile & 1;
        if (k_tile + 1 < num_k_tiles) {
            issue_tile(k_tile + 1, (k_tile + 1) & 1);
            ik_cp_async_wait<1>();
        } else {
            ik_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_sub = 0; k_sub < kBK; k_sub += 32) {
            const int k_lo = k_sub + thread_in_group * 4;
            const int k_hi = k_lo + 16;

            uint32_t a_reg[2][4];
            uint32_t b_reg[2][2];

            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int r0 = warp_m + wi * 16 + group_id;
                const int r1 = r0 + 8;
                a_reg[wi][0] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r0][k_lo]);
                a_reg[wi][1] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r1][k_lo]);
                a_reg[wi][2] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r0][k_hi]);
                a_reg[wi][3] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r1][k_hi]);
            }
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                const int bn = warp_n + wj * 8 + group_id;
                b_reg[wj][0] = *reinterpret_cast<const uint32_t*>(&smem_b[stage][bn][k_lo]);
                b_reg[wj][1] = *reinterpret_cast<const uint32_t*>(&smem_b[stage][bn][k_hi]);
            }

            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                #pragma unroll
                for (int wj = 0; wj < 2; ++wj) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(d[wi][wj][0]), "+r"(d[wi][wj][1]), "+r"(d[wi][wj][2]), "+r"(d[wi][wj][3])
                        : "r"(a_reg[wi][0]), "r"(a_reg[wi][1]), "r"(a_reg[wi][2]), "r"(a_reg[wi][3]),
                          "r"(b_reg[wj][0]), "r"(b_reg[wj][1]));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        const int c_row0 = cta_row + warp_m + wi * 16 + group_id;
        const int c_row1 = c_row0 + 8;
        const float sa0 = (c_row0 < M && a_scale) ? a_scale[c_row0] : 1.0f;
        const float sa1 = (c_row1 < M && a_scale) ? a_scale[c_row1] : 1.0f;
        #pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
            const int c_col0 = cta_col + warp_n + wj * 8 + thread_in_group * 2;
            const int c_col1 = c_col0 + 1;
            const float sb0 = (c_col0 < N && b_scale) ? b_scale[c_col0] : 1.0f;
            const float sb1 = (c_col1 < N && b_scale) ? b_scale[c_col1] : 1.0f;
            if (c_row0 < M && c_col0 < N) C[static_cast<size_t>(c_row0) * N + c_col0] = static_cast<float>(d[wi][wj][0]) * sa0 * sb0;
            if (c_row0 < M && c_col1 < N) C[static_cast<size_t>(c_row0) * N + c_col1] = static_cast<float>(d[wi][wj][1]) * sa0 * sb1;
            if (c_row1 < M && c_col0 < N) C[static_cast<size_t>(c_row1) * N + c_col0] = static_cast<float>(d[wi][wj][2]) * sa1 * sb0;
            if (c_row1 < M && c_col1 < N) C[static_cast<size_t>(c_row1) * N + c_col1] = static_cast<float>(d[wi][wj][3]) * sa1 * sb1;
        }
    }
}

// ============================================================================
// 3. Blackwell sm_120a Native NVFP4 (64x64x128 2-Stage cp.async + 2D Swizzle)
// ============================================================================

__global__ void __launch_bounds__(256, 2)
kernel_gemm_nvfp4_tc_sm120(const uint8_t* __restrict__ A_fp4,
                           const uint8_t* __restrict__ A_sf,
                           const uint8_t* __restrict__ B_fp4,
                           const uint8_t* __restrict__ B_sf,
                           float* __restrict__ C,
                           float alpha_scale2,
                           int M, int N, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kBK = 128;
    constexpr int kBKBytes = kBK / 2;           // 64 bytes
    constexpr int kBKSf = kBK / 16;             // 8 scale bytes
    constexpr int kDataStride = kBKBytes + 16;  // 80 bytes (16B aligned)
    constexpr int kSfStride = kBKSf + 8;        // 16 bytes (8B & 16B aligned)

    __shared__ alignas(16) uint8_t smem_a[2][kBM][kDataStride];
    __shared__ alignas(16) uint8_t smem_b[2][kBN][kDataStride];
    __shared__ alignas(16) uint8_t smem_sfa[2][kBM][kSfStride];
    __shared__ alignas(16) uint8_t smem_sfb[2][kBN][kSfStride];

    const int grid_m = (M + kBM - 1) / kBM;
    const int grid_n = (N + kBN - 1) / kBN;
    int tile_m = 0, tile_n = 0;
    swizzle_cta_2d(grid_m, grid_n, 4, tile_m, tile_n);

    const int cta_row = tile_m * kBM;
    const int cta_col = tile_n * kBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = (warp_id / 4) * 32;
    const int warp_n = (warp_id % 4) * 16;

    const int group_id = lane_id >> 2;
    const int thread_in_group = lane_id & 3;
    const int k_half = K >> 1;
    const int k_sf = K >> 4;

    float d[2][2][4];
    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        #pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
            d[wi][wj][0] = 0.0f; d[wi][wj][1] = 0.0f; d[wi][wj][2] = 0.0f; d[wi][wj][3] = 0.0f;
        }
    }

    const int ld_row = tid / 4;
    const int ld_col = (tid % 4) * 16;
    const int num_k_tiles = (K + kBK - 1) / kBK;

    auto issue_tile = [&](int k_tile, int stage) {
        const int kb0 = (k_tile * kBK) >> 1;
        const int sf0 = (k_tile * kBK) >> 4;
        const int g_a_row = cta_row + ld_row;
        const int g_b_row = cta_col + ld_row;
        const int g_kb = kb0 + ld_col;

        if (g_a_row < M && (k_half % 16 == 0) && (g_kb + 15) < k_half) {
            ik_cp_async_cg_16b(&smem_a[stage][ld_row][ld_col], A_fp4 + static_cast<size_t>(g_a_row) * k_half + g_kb);
        } else {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                smem_a[stage][ld_row][ld_col + e] =
                    (g_a_row < M && (g_kb + e) < k_half) ? A_fp4[static_cast<size_t>(g_a_row) * k_half + g_kb + e] : 0;
            }
        }
        if (g_b_row < N && (k_half % 16 == 0) && (g_kb + 15) < k_half) {
            ik_cp_async_cg_16b(&smem_b[stage][ld_row][ld_col], B_fp4 + static_cast<size_t>(g_b_row) * k_half + g_kb);
        } else {
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                smem_b[stage][ld_row][ld_col + e] =
                    (g_b_row < N && (g_kb + e) < k_half) ? B_fp4[static_cast<size_t>(g_b_row) * k_half + g_kb + e] : 0;
            }
        }

        if (tid < kBM) {
            const int r = cta_row + tid;
            if (r < M && (k_sf % 8 == 0) && (sf0 + 7) < k_sf) {
                *reinterpret_cast<uint64_t*>(&smem_sfa[stage][tid][0]) =
                    *reinterpret_cast<const uint64_t*>(A_sf + static_cast<size_t>(r) * k_sf + sf0);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    smem_sfa[stage][tid][e] = (r < M && (sf0 + e) < k_sf) ? A_sf[static_cast<size_t>(r) * k_sf + sf0 + e] : 0;
                }
            }
        } else if (tid < kBM + kBN) {
            const int r_local = tid - kBM;
            const int r = cta_col + r_local;
            if (r < N && (k_sf % 8 == 0) && (sf0 + 7) < k_sf) {
                *reinterpret_cast<uint64_t*>(&smem_sfb[stage][r_local][0]) =
                    *reinterpret_cast<const uint64_t*>(B_sf + static_cast<size_t>(r) * k_sf + sf0);
            } else {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    smem_sfb[stage][r_local][e] = (r < N && (sf0 + e) < k_sf) ? B_sf[static_cast<size_t>(r) * k_sf + sf0 + e] : 0;
                }
            }
        }
        ik_cp_async_commit();
    };

    if (num_k_tiles > 0) issue_tile(0, 0);

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int stage = k_tile & 1;
        if (k_tile + 1 < num_k_tiles) {
            issue_tile(k_tile + 1, (k_tile + 1) & 1);
            ik_cp_async_wait<1>();
        } else {
            ik_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int kb_lo = k_sub * 32 + thread_in_group * 4;
            const int kb_hi = kb_lo + 16;
            const int sf_off = k_sub * 4;

            uint32_t a_reg[2][4];
            uint32_t b_reg[2][2];
            uint32_t sfa_reg[2];
            uint32_t sfb_reg[2];

            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int r0 = warp_m + wi * 16 + group_id;
                const int r1 = r0 + 8;
                a_reg[wi][0] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r0][kb_lo]);
                a_reg[wi][1] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r1][kb_lo]);
                a_reg[wi][2] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r0][kb_hi]);
                a_reg[wi][3] = *reinterpret_cast<const uint32_t*>(&smem_a[stage][r1][kb_hi]);
                // With thread-id-a = 0 the first two lanes of a quad supply
                // the scale vectors for its lower and upper output rows.
                const int scale_row = r0 + (thread_in_group & 1) * 8;
                sfa_reg[wi] = *reinterpret_cast<const uint32_t*>(&smem_sfa[stage][scale_row][sf_off]);
            }
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                const int bn = warp_n + wj * 8 + group_id;
                b_reg[wj][0] = *reinterpret_cast<const uint32_t*>(&smem_b[stage][bn][kb_lo]);
                b_reg[wj][1] = *reinterpret_cast<const uint32_t*>(&smem_b[stage][bn][kb_hi]);
                sfb_reg[wj] = *reinterpret_cast<const uint32_t*>(&smem_sfb[stage][bn][sf_off]);
            }

            const uint16_t bid = 0;
            const uint16_t tid_sf = 0;
            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                #pragma unroll
                for (int wj = 0; wj < 2; ++wj) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                        "%10, {%11, %12}, %13, {%11, %12};\n"
                        : "+f"(d[wi][wj][0]), "+f"(d[wi][wj][1]), "+f"(d[wi][wj][2]), "+f"(d[wi][wj][3])
                        : "r"(a_reg[wi][0]), "r"(a_reg[wi][1]), "r"(a_reg[wi][2]), "r"(a_reg[wi][3]),
                          "r"(b_reg[wj][0]), "r"(b_reg[wj][1]),
                          "r"(sfa_reg[wi]), "h"(bid), "h"(tid_sf), "r"(sfb_reg[wj]));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
        const int c_row0 = cta_row + warp_m + wi * 16 + group_id;
        const int c_row1 = c_row0 + 8;
        #pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
            const int c_col0 = cta_col + warp_n + wj * 8 + thread_in_group * 2;
            const int c_col1 = c_col0 + 1;
            if (c_row0 < M && c_col0 < N) C[static_cast<size_t>(c_row0) * N + c_col0] = d[wi][wj][0] * alpha_scale2;
            if (c_row0 < M && c_col1 < N) C[static_cast<size_t>(c_row0) * N + c_col1] = d[wi][wj][1] * alpha_scale2;
            if (c_row1 < M && c_col0 < N) C[static_cast<size_t>(c_row1) * N + c_col0] = d[wi][wj][2] * alpha_scale2;
            if (c_row1 < M && c_col1 < N) C[static_cast<size_t>(c_row1) * N + c_col1] = d[wi][wj][3] * alpha_scale2;
        }
    }
#else
    // sm_86 fallback: decode NVFP4 in registers and accumulate in FP32.
    // Correctness path; Blackwell keeps the native block-scale MMA above.
    const int linear = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                       static_cast<int>(threadIdx.x);
    if (linear >= M * N) return;
    const int row = linear / N;
    const int col = linear - row * N;
    const uint8_t* a_row = A_fp4 + static_cast<size_t>(row) * (K >> 1);
    const uint8_t* b_row = B_fp4 + static_cast<size_t>(col) * (K >> 1);
    const uint8_t* a_sf = A_sf + static_cast<size_t>(row) * (K >> 4);
    const uint8_t* b_sf = B_sf + static_cast<size_t>(col) * (K >> 4);
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const uint8_t apack = a_row[k >> 1];
        const uint8_t bpack = b_row[k >> 1];
        const uint8_t acode = (k & 1) ? (apack >> 4) : (apack & 0x0Fu);
        const uint8_t bcode = (k & 1) ? (bpack >> 4) : (bpack & 0x0Fu);
        const float av = decode_e2m1(acode) * decode_ue4m3(a_sf[k >> 4]);
        const float bv = decode_e2m1(bcode) * decode_ue4m3(b_sf[k >> 4]);
        acc = fmaf(av, bv, acc);
    }
    C[static_cast<size_t>(row) * N + col] = acc * alpha_scale2;
#endif
}

// ============================================================================
// 4. Decode GEMV Kernels (Q8_ROW __dp4a, F32, SF4/NVFP4, S2_K/S3_K/S6_K)
// ============================================================================

template<bool Bf16>
__global__ void kernel_embed_q8_row_lookup(const uint8_t* __restrict__ embed_q8_row,
                                           const float* __restrict__ embed_norm_w,
                                           float* __restrict__ out_h,
                                           int token_id,
                                           int vocab_size,
                                           int hidden_dim,
                                           float eps) {
    const int safe_id = (token_id >= 0 && token_id < vocab_size) ? token_id : 0;
    const float* scales = reinterpret_cast<const float*>(embed_q8_row);
    const int8_t* rows = reinterpret_cast<const int8_t*>(scales + vocab_size);
    const int8_t* row = rows + static_cast<size_t>(safe_id) * hidden_dim;
    const float sc = Bf16 ? 1.0f : scales[safe_id];
    const auto* bf16_row = reinterpret_cast<const __nv_bfloat16*>(embed_q8_row) + static_cast<size_t>(safe_id) * hidden_dim;

    __shared__ float ssum[32];
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < hidden_dim; i += blockDim.x) {
        const float v = Bf16 ? __bfloat162float(bf16_row[i]) : static_cast<float>(row[i]) * sc;
        out_h[i] = v;
        ss = fmaf(v, v, ss);
    }
    if (embed_norm_w != nullptr) {
        ss = warp_reduce_sum(ss);
        if ((tid & 31) == 0) ssum[tid >> 5] = ss;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < (blockDim.x >> 5)) ? ssum[tid] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (tid == 0) ssum[0] = rsqrtf(tot / static_cast<float>(hidden_dim) + eps);
        }
        __syncthreads();
        const float inv = ssum[0];
        for (int i = tid; i < hidden_dim; i += blockDim.x) {
            out_h[i] = out_h[i] * inv * embed_norm_w[i];
        }
    }
}

__global__ void kernel_quantize_f32_to_i8(const float* __restrict__ x,
                                          int8_t* __restrict__ x_q,
                                          float* __restrict__ x_scale,
                                          int K) {
    __shared__ float smax[32];
    const int tid = threadIdx.x;
    float local_max = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(x[i]));
    }
    local_max = warp_reduce_max(local_max);
    if ((tid & 31) == 0) smax[tid >> 5] = local_max;
    __syncthreads();

    float gmax = 0.0f;
    if (tid < 32) {
        gmax = (tid < (blockDim.x >> 5)) ? smax[tid] : 0.0f;
        gmax = warp_reduce_max(gmax);
        if (tid == 0) {
            const float sc = (gmax > 1e-12f) ? (gmax / 127.0f) : 1.0f;
            smax[0] = sc;
            x_scale[0] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = 1.0f / smax[0];
    for (int i = tid; i < K; i += blockDim.x) {
        int v = __float2int_rn(x[i] * inv_sc);
        v = max(-127, min(127, v));
        x_q[i] = static_cast<int8_t>(v);
    }
}

__global__ void kernel_gemv_q8_row(const uint8_t* __restrict__ w_q8_row,
                                   const int8_t* __restrict__ x_q,
                                   const float* __restrict__ x_scale,
                                   float* __restrict__ y,
                                   int N, int K) {
    // 1 warp per output row -> 8 warps (256 threads) per block
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    if (row >= N) return;

    const float* w_scales = reinterpret_cast<const float*>(w_q8_row);
    const int8_t* rows = reinterpret_cast<const int8_t*>(w_scales + N);
    const int8_t* w_row = rows + static_cast<size_t>(row) * K;

    int32_t acc = 0;
    const int k4 = K >> 2;
    const int32_t* w32 = reinterpret_cast<const int32_t*>(w_row);
    const int32_t* x32 = reinterpret_cast<const int32_t*>(x_q);

    for (int i = lane; i < k4; i += 32) {
        acc = __dp4a(w32[i], x32[i], acc);
    }

    // Warp reduce int32
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        y[row] = static_cast<float>(acc) * w_scales[row] * x_scale[0];
    }
}

__global__ void kernel_gemv_q8_row_f32(const uint8_t* __restrict__ weights, const float* __restrict__ input,
                                       float* __restrict__ output, int rows, int width) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const auto* scales = reinterpret_cast<const float*>(weights);
    const auto* packed = reinterpret_cast<const int8_t*>(scales + rows) + static_cast<size_t>(row) * width;
    float total = 0.0f;
    if ((width & 3) == 0) {
        const int w4 = width >> 2;
        const auto* packed4 = reinterpret_cast<const char4*>(packed);
        const auto* input4 = reinterpret_cast<const float4*>(input);
        for (int idx = lane; idx < w4; idx += 32) {
            const char4 wv = packed4[idx];
            const float4 xv = input4[idx];
            total = fmaf(static_cast<float>(wv.x), xv.x, total);
            total = fmaf(static_cast<float>(wv.y), xv.y, total);
            total = fmaf(static_cast<float>(wv.z), xv.z, total);
            total = fmaf(static_cast<float>(wv.w), xv.w, total);
        }
    } else {
        for (int index = lane; index < width; index += 32) {
            total = fmaf(static_cast<float>(packed[index]), input[index], total);
        }
    }
    total = warp_reduce_sum(total);
    if (lane == 0) output[row] = total * scales[row];
}

// Adjacent MMA output columns accumulate W*hi(x) and W*lo(x), respectively.
// A single instruction computes both dot products from the same weight fragment.
__device__ __forceinline__ uint32_t activation_pair(const float* input, bool residual) {
    const float2 x = *reinterpret_cast<const float2*>(input);
    auto a = __float2bfloat16_rn(x.x);
    auto b = __float2bfloat16_rn(x.y);
    if (residual) {
        a = __float2bfloat16_rn(x.x - __bfloat162float(a));
        b = __float2bfloat16_rn(x.y - __bfloat162float(b));
    }
    return uint32_t(__bfloat16_as_ushort(a)) | (uint32_t(__bfloat16_as_ushort(b)) << 16);
}

__global__ void kernel_gemv_bf16_tc(const __nv_bfloat16* weights, const float* input,
                                    float* output, int rows, int width) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const int row = 16 * blockIdx.x + lane / 4;
    const bool residual = ((lane / 4) & 1) != 0;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int tile = warp * 16; tile < width; tile += 4 * 16) {
        const int k = tile + 2 * (lane & 3);
        const size_t at = static_cast<size_t>(row) * width + k;
        const size_t next = at + 8ULL * width;
        const auto a0 = row < rows ? *reinterpret_cast<const uint32_t*>(weights + at) : 0u;
        const auto a1 = row + 8 < rows ? *reinterpret_cast<const uint32_t*>(weights + next) : 0u;
        const auto a2 = row < rows ? *reinterpret_cast<const uint32_t*>(weights + at + 8) : 0u;
        const auto a3 = row + 8 < rows ? *reinterpret_cast<const uint32_t*>(weights + next + 8) : 0u;
        const auto b0 = activation_pair(input + k, residual);
        const auto b1 = activation_pair(input + k + 8, residual);
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    __shared__ float partials[4][16];
    if ((lane & 3) == 0) {
        partials[warp][lane / 4] = d0 + d1;
        partials[warp][8 + lane / 4] = d2 + d3;
    }
    __syncthreads();
    const int out = 16 * blockIdx.x + threadIdx.x;
    if (threadIdx.x < 16 && out < rows) {
        const int r = threadIdx.x;
        output[out] = (partials[0][r] + partials[1][r]) + (partials[2][r] + partials[3][r]);
    }
}

// INT8 MMA broadcasts one activation vector across the eight output columns of each tile.
// Four warps split the K groups. Each group has its own activation scale.
__global__ void kernel_gemv_q8_group_tc(const uint8_t* weights, const int8_t* codes, const float* scales,
                                        float* output, int rows, int width) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const int row = 16 * blockIdx.x + lane / 4;
    const auto* row_scales = reinterpret_cast<const float*>(weights);
    const auto* packed = reinterpret_cast<const int8_t*>(row_scales + rows);
    float low = 0.0f, high = 0.0f;
    for (int group = warp; group < width / 64; group += 4) {
        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = 64 * group + 32 * half + 4 * (lane & 3);
            const size_t index = static_cast<size_t>(row) * width + col;
            const size_t stride = 8ULL * width;
            const auto a0 = row < rows ? *reinterpret_cast<const uint32_t*>(packed + index) : 0u;
            const auto a1 = row + 8 < rows ? *reinterpret_cast<const uint32_t*>(packed + index + stride) : 0u;
            const auto a2 = row < rows ? *reinterpret_cast<const uint32_t*>(packed + index + 16) : 0u;
            const auto a3 = row + 8 < rows ? *reinterpret_cast<const uint32_t*>(packed + index + stride + 16) : 0u;
            const auto b0 = *reinterpret_cast<const uint32_t*>(codes + col);
            const auto b1 = *reinterpret_cast<const uint32_t*>(codes + col + 16);
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        low = fmaf(static_cast<float>(d0), scales[group], low);
        high = fmaf(static_cast<float>(d2), scales[group], high);
    }
    __shared__ float partials[4][16];
    if ((lane & 3) == 0) {
        partials[warp][lane / 4] = low;
        partials[warp][8 + lane / 4] = high;
    }
    __syncthreads();
    const int out_row = 16 * blockIdx.x + threadIdx.x;
    if (threadIdx.x < 16 && out_row < rows) {
        float sum = 0;
        for (int w = 0; w < 4; ++w) sum += partials[w][threadIdx.x];
        output[out_row] = sum * row_scales[out_row];
    }
}

__global__ void kernel_round_q8_g64(const float* input, float* output, int groups,
                                    int8_t* codes, float* scales) {
    const int group = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (group >= groups) return;
    const int index = group * 64 + lane * 2;
    const float first = input[index];
    const float second = input[index + 1];
    const float maximum = __shfl_sync(0xffffffffU, warp_reduce_max(fmaxf(fabsf(first), fabsf(second))), 0);
    const float scale = maximum * (1.0f / 127.0f);
    const float inverse = maximum > 0.0f ? 127.0f / maximum : 0.0f;
    const auto a = static_cast<int8_t>(max(-127, min(127, __float2int_rn(first * inverse))));
    const auto b = static_cast<int8_t>(max(-127, min(127, __float2int_rn(second * inverse))));
    output[index] = static_cast<float>(a) * scale;
    output[index + 1] = static_cast<float>(b) * scale;
    if (codes) {
        codes[index] = a;
        codes[index + 1] = b;
        if (lane == 0) scales[group] = scale;
    }
}

template <typename Weight>
__global__ void kernel_gemv_dense(const Weight* __restrict__ W,
                                const float* __restrict__ bias,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                int N, int K) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    if (row >= N) return;

    const Weight* w_row = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        acc = fmaf(static_cast<float>(w_row[i]), x[i], acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc + (bias ? bias[row] : 0.0f);
    }
}

__global__ void kernel_gemv_sf4_nvfp4(const uint8_t* __restrict__ w_blob,
                                      const float* __restrict__ outer_scales,
                                      int outer_index,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      int N, int K) {
    // Vectorized SF4/NVFP4 decode GEMV:
    // - Single 64-bit load of 16 packed E2M1 weights + four 128-bit float4 activation loads
    // - Native Blackwell sm_120a HW e2m1x2 -> half2 conversion via __nv_cvt_fp4x2_to_halfraw2
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    if (row >= N) return;

    const size_t weight_bytes = static_cast<size_t>(N) * (K >> 1);
    const uint8_t* w_row = w_blob + static_cast<size_t>(row) * (K >> 1);
    const uint8_t* s_row = w_blob + weight_bytes + static_cast<size_t>(row) * (K >> 4);
    const float scale2 = outer_scales[outer_index] / outer_scales[outer_index + 1];

    const int n_blocks = K >> 4;
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const float sc = decode_ue4m3(s_row[b]);
        const uint64_t packed64 = *reinterpret_cast<const uint64_t*>(w_row + b * 8);
        const float4* x4 = reinterpret_cast<const float4*>(x + b * 16);
        float blk_sum = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 xv = x4[g];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            const __nv_fp4x2_storage_t p0 = static_cast<__nv_fp4x2_storage_t>((packed64 >> (g * 16)) & 0xFFu);
            const __nv_fp4x2_storage_t p1 = static_cast<__nv_fp4x2_storage_t>((packed64 >> (g * 16 + 8)) & 0xFFu);
            const float2 w01 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(p0, __NV_E2M1)));
            const float2 w23 = __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(p1, __NV_E2M1)));
            blk_sum = fmaf(w01.x, xv.x, blk_sum);
            blk_sum = fmaf(w01.y, xv.y, blk_sum);
            blk_sum = fmaf(w23.x, xv.z, blk_sum);
            blk_sum = fmaf(w23.y, xv.w, blk_sum);
#else
            const uint64_t pair0 = (packed64 >> (g * 16)) & 0xFFu;
            const uint64_t pair1 = (packed64 >> (g * 16 + 8)) & 0xFFu;
            const float w0 = decode_e2m1(static_cast<uint8_t>(pair0 & 0x0Fu));
            const float w1 = decode_e2m1(static_cast<uint8_t>(pair0 >> 4));
            const float w2 = decode_e2m1(static_cast<uint8_t>(pair1 & 0x0Fu));
            const float w3 = decode_e2m1(static_cast<uint8_t>(pair1 >> 4));
            blk_sum = fmaf(w0, xv.x, blk_sum);
            blk_sum = fmaf(w1, xv.y, blk_sum);
            blk_sum = fmaf(w2, xv.z, blk_sum);
            blk_sum = fmaf(w3, xv.w, blk_sum);
#endif
        }
        acc = fmaf(blk_sum, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc * scale2;
    }
}

__global__ void kernel_gemv_mx8(const uint8_t* matrix, const float* input, float* output,
                                int rows, int width) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const size_t start = static_cast<size_t>(row) * width;
    const auto* scales = matrix + static_cast<size_t>(rows) * width + start / 32;
    float sum = 0.0f;
    for (int column = lane; column < width; column += 32) {
        const uint8_t exponent = scales[column / 32];
        const float scale = exponent == 255 ? 0.0f : ldexpf(1.0f, int(exponent) - 127);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
        const auto value = __nv_cvt_fp8_to_halfraw(matrix[start + column], __NV_E4M3);
        sum = fmaf(__half2float(__half(value)) * scale, input[column], sum);
#else
        const uint8_t raw = matrix[start + column];
        const uint32_t exp_field = (raw >> 3) & 0x0Fu;
        const uint32_t mantissa = raw & 0x07u;
        const float decoded = exp_field == 0
            ? ldexpf(static_cast<float>(mantissa), -9)
            : (exp_field == 0x0Fu ? 0.0f
                                  : ldexpf(static_cast<float>(8u + mantissa),
                                           static_cast<int>(exp_field) - 10));
        sum = fmaf(decoded * scale, input[column], sum);
#endif
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) output[row] = sum;
}

__global__ void kernel_gemv_strata_quant(const uint8_t* __restrict__ w_blob,
                                         int bpw,
                                         int rows_per_group,
                                         const float* __restrict__ x,
                                         float* __restrict__ y,
                                         int N, int K) {
    // Generic low-bit superblock (256 elements) GEMV for S2_K / S3_K / S6_K.
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    if (row >= N) return;

    const int n_blk = (K * rows_per_group) / 256;
    const size_t blk_bytes = static_cast<size_t>(sk::block_bytes(bpw));
    const uint8_t* group = w_blob + static_cast<size_t>(row / rows_per_group) * n_blk * blk_bytes;

    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        const int packed = sk::column_in_group(row, i, K, rows_per_group);
        const uint8_t* bp = group + (packed >> 8) * blk_bytes;
        // The scale follows the .strata layout and applies per 64-weight group.
        const __half d_h = *reinterpret_cast<const __half*>(bp);
        const float d = __half2float(d_h);
        acc = fmaf(sk::weight(bp, bpw, packed & 255, d), x[i], acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// ============================================================================
// 5. Inkling-2-Mini Architectural Kernels
// ============================================================================

__global__ void kernel_rmsnorm(const float* __restrict__ x,
                               const float* __restrict__ w,
                               float* __restrict__ y,
                               int D, float eps) {
    __shared__ float ssum[32];
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) ssum[tid >> 5] = ss;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < (blockDim.x >> 5)) ? ssum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) ssum[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();

    const float inv = ssum[0];
    for (int i = tid; i < D; i += blockDim.x) {
        y[i] = x[i] * inv * (w ? w[i] : 1.0f);
    }
}

__global__ void kernel_depth_mix(const float* blocks, int count, const float* current,
                                 const float* query, float* output, int width) {
    __shared__ float dot[256], square[256], scores[65], inv_rms[65];
    const int thread = threadIdx.x;
    for (int index = 0; index <= count; ++index) {
        const float* state = index == count ? current : blocks + static_cast<size_t>(index) * width;
        float total = 0.0f;
        float norm = 0.0f;
        for (int channel = thread; channel < width; channel += blockDim.x) {
            const float value = state[channel];
            total = fmaf(query[channel], value, total);
            norm = fmaf(value, value, norm);
        }
        dot[thread] = total;
        square[thread] = norm;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (thread < stride) {
                dot[thread] += dot[thread + stride];
                square[thread] += square[thread + stride];
            }
            __syncthreads();
        }
        if (thread == 0) {
            inv_rms[index] = rsqrtf(square[0] / width + 1e-6f);
            scores[index] = dot[0] * inv_rms[index] * rsqrtf(static_cast<float>(width));
        }
        __syncthreads();
    }
    if (thread == 0) {
        float maximum = scores[0];
        for (int index = 1; index <= count; ++index) maximum = fmaxf(scores[index], maximum);
        float sum = 0.0f;
        for (int index = 0; index <= count; ++index) {
            scores[index] = expf(scores[index] - maximum);
            sum += scores[index];
        }
        for (int index = 0; index <= count; ++index) scores[index] *= inv_rms[index] / sum;
    }
    __syncthreads();
    for (int channel = thread; channel < width; channel += blockDim.x) {
        float value = scores[count] * current[channel];
        for (int index = 0; index < count; ++index) {
            value = fmaf(scores[index], blocks[static_cast<size_t>(index) * width + channel], value);
        }
        output[channel] = value;
    }
}

__global__ void kernel_sconv4_step(const float* x,
                                   const float* __restrict__ w,
                                   float* __restrict__ state,
                                   float* y,
                                   int D, const float* dynamic_taps, int heads) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float* st = state + d * 3;
    const float s0 = st[0];
    const float s1 = st[1];
    const float s2 = st[2];
    const float cur = x[d];
    if (dynamic_taps) {
        const float* taps = dynamic_taps + (d / (D / heads)) * 4;
        y[d] = (cur + (w[d] + taps[0]) * cur + (w[D + d] + taps[1]) * s2 +
                (w[2 * D + d] + taps[2]) * s1 + (w[3 * D + d] + taps[3]) * s0) / 3.0f;
    } else {
        const float* wd = w + d * 4;
        y[d] = (cur + wd[0] * s0 + wd[1] * s1 + wd[2] * s2 + wd[3] * cur) * 0.4472135955f;
    }
    st[0] = s1;
    st[1] = s2;
    st[2] = cur;
}

__global__ void kernel_kv_append_k8v8(const float* __restrict__ k_in,
                                      const float* __restrict__ v_in,
                                      int8_t* __restrict__ k_cache,
                                      float* __restrict__ k_scale_cache,
                                      int8_t* __restrict__ v_cache,
                                      float* __restrict__ v_scale_cache,
                                      int n_kv_heads,
                                      int head_dim,
                                      int pos,
                                      int max_seq,
                                      float qk_clip_thresh,
                                      float eps) {
    // 1 block (128 threads) per KV head
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= n_kv_heads || d >= head_dim) return;

    const float kv = k_in[h * head_dim + d];
    const float vv = v_in[h * head_dim + d];

    // Compute L2 norm of K and RMS norm of V across head_dim=128 (4 warps)
    __shared__ float sk[4], sv[4], smax_k[4], smax_v[4];
    const int wid = d >> 5;
    const int lane = d & 31;

    float k_ss = warp_reduce_sum(kv * kv);
    float v_ss = warp_reduce_sum(vv * vv);
    if (lane == 0) {
        sk[wid] = k_ss;
        sv[wid] = v_ss;
    }
    __syncthreads();

    const float k_norm = sqrtf(sk[0] + sk[1] + sk[2] + sk[3]) + 1e-6f;
    const float k_clip = fminf(1.0f, qk_clip_thresh / k_norm);
    float k_val = kv * k_clip;

    float v_inv_rms = rsqrtf((sv[0] + sv[1] + sv[2] + sv[3]) / static_cast<float>(head_dim) + eps);
    float v_val = vv * v_inv_rms;

    float km = warp_reduce_max(fabsf(k_val));
    float vm = warp_reduce_max(fabsf(v_val));
    if (lane == 0) {
        smax_k[wid] = km;
        smax_v[wid] = vm;
    }
    __syncthreads();

    float k_max = fmaxf(fmaxf(smax_k[0], smax_k[1]), fmaxf(smax_k[2], smax_k[3]));
    float v_max = fmaxf(fmaxf(smax_v[0], smax_v[1]), fmaxf(smax_v[2], smax_v[3]));
    float k_sc = (k_max > 1e-12f) ? (k_max / 127.0f) : 1.0f;
    float v_sc = (v_max > 1e-12f) ? (v_max / 127.0f) : 1.0f;

    const size_t base = (static_cast<size_t>(h) * max_seq + pos) * head_dim + d;
    k_cache[base] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(k_val / k_sc))));
    v_cache[base] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(v_val / v_sc))));
    if (d == 0) {
        k_scale_cache[static_cast<size_t>(h) * max_seq + pos] = k_sc;
        v_scale_cache[static_cast<size_t>(h) * max_seq + pos] = v_sc;
    }
}

__global__ void kernel_relative_logits(const float* __restrict__ r,
                                       const float* __restrict__ r_scale, bool shared_scale,
                                       const float* __restrict__ projection,
                                       float* __restrict__ table, int dim, int extent,
                                       float clip, float tau) {
    const int tid = threadIdx.x;
    const int q_head = blockIdx.x;
    __shared__ float query[32];
    if (tid < 32) {
        const int base = q_head * dim;
        const float weight = r_scale && tid < dim ? r_scale[(shared_scale ? 0 : base) + tid] : 1.0f;
        const float v = tid < dim ? r[base + tid] * weight : 0.0f;
        const float norm = sqrtf(warp_reduce_sum(v * v));
        const float gain = __shfl_sync(0xffffffffU, fminf(1.0f, clip / (norm + 1e-6f)), 0);
        query[tid] = v * gain * tau;
    }
    __syncthreads();
    for (int distance = tid; distance < extent; distance += blockDim.x) {
        float sum = 0.0f;
        for (int i = 0; i < dim; ++i) {
            sum = fmaf(query[i], projection[i * extent + distance], sum);
        }
        table[q_head * extent + distance] = sum;
    }
}

__global__ void kernel_gqa_decode_k8v8(const float* __restrict__ q,
                                       const float* __restrict__ q_scale,
                                       bool shared_q_scale,
                                       const float* __restrict__ rel_logits,
                                       int rel_extent,
                                       const float* __restrict__ gate_attn,
                                       const float* __restrict__ sink_logits,
                                       const int8_t* __restrict__ k_cache,
                                       const float* __restrict__ k_scale_cache,
                                       const int8_t* __restrict__ v_cache,
                                       const float* __restrict__ v_scale_cache,
                                       float* __restrict__ out,
                                       int n_q_heads,
                                       int n_kv_heads,
                                       int head_dim,
                                       int seq_len,
                                       int max_seq,
                                       int window_size,
                                       float qk_clip_thresh,
                                       float tau) {
    // 1 block (128 threads = head_dim) per Q head
    const int qh = blockIdx.x;
    const int d = threadIdx.x;
    if (qh >= n_q_heads || d >= head_dim) return;

    const int kvh = qh / (n_q_heads / n_kv_heads);
    const int q_offset = qh * head_dim + d;
    const float qv_raw = q[q_offset] * (q_scale ? q_scale[shared_q_scale ? d : q_offset] : 1.0f);

    // Double-buffered sq[2][4] halves __syncthreads() per token (saves up to 131,072 syncs @ 131K ctx!)
    __shared__ float sq[2][4];
    const int wid = d >> 5;
    const int lane = d & 31;
    float q_ss = warp_reduce_sum(qv_raw * qv_raw);
    if (lane == 0) sq[0][wid] = q_ss;
    __syncthreads();
    const float q_norm = sqrtf(sq[0][0] + sq[0][1] + sq[0][2] + sq[0][3]) + 1e-6f;
    const float q_clip = fminf(1.0f, qk_clip_thresh / q_norm);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim)) * tau;
    const float qv = qv_raw * q_clip * inv_sqrt_d;

    const int start_pos = (window_size > 0 && seq_len > window_size) ? (seq_len - window_size) : 0;

    // Online FlashDecoding softmax with learned attention sink
    float m_i = sink_logits ? sink_logits[qh] : -1e30f;
    float l_i = sink_logits ? 1.0f : 0.0f;
    float o_i = 0.0f;

    const int8_t* kc_head = k_cache + static_cast<size_t>(kvh) * max_seq * head_dim;
    const float* ks_head = k_scale_cache + static_cast<size_t>(kvh) * max_seq;
    const int8_t* vc_head = v_cache + static_cast<size_t>(kvh) * max_seq * head_dim;
    const float* vs_head = v_scale_cache + static_cast<size_t>(kvh) * max_seq;

    int buf_sel = 1;
    for (int t = start_pos; t < seq_len; ++t) {
        const int slot = window_size > 0 ? t % max_seq : t;
        const float k_val = static_cast<float>(kc_head[static_cast<size_t>(slot) * head_dim + d]) * ks_head[slot];
        float dot = warp_reduce_sum(qv * k_val);
        if (lane == 0) sq[buf_sel][wid] = dot;
        __syncthreads();
        const int distance = seq_len - 1 - t;
        const float bias = rel_logits && distance < rel_extent ? rel_logits[qh * rel_extent + distance] : 0.0f;
        const float score = sq[buf_sel][0] + sq[buf_sel][1] + sq[buf_sel][2] + sq[buf_sel][3] + bias;
        buf_sel ^= 1;

        const float m_new = fmaxf(m_i, score);
        const float exp_old = expf(m_i - m_new);
        const float exp_cur = expf(score - m_new);
        l_i = l_i * exp_old + exp_cur;

        const float v_val = static_cast<float>(vc_head[static_cast<size_t>(slot) * head_dim + d]) * vs_head[slot];
        o_i = o_i * exp_old + exp_cur * v_val;
        m_i = m_new;
    }

    float res = (l_i > 1e-12f) ? (o_i / l_i) : 0.0f;
    if (gate_attn) {
        const float g = 1.0f / (1.0f + expf(-gate_attn[qh * head_dim + d]));
        res *= g;
    }
    out[qh * head_dim + d] = res;
}

__global__ void kernel_loop_controller_rank64(const float* h_cur,
                                              const float* __restrict__ h_prev,
                                              const float* __restrict__ w_down,
                                              const float* __restrict__ w_forget,
                                              const float* __restrict__ w_gain,
                                              float* h_out,
                                              int D, int rank) {
    __shared__ float z[64], cur_squares[256], prev_squares[256];
    const int tid = threadIdx.x;
    float cur = 0.0f, prev = 0.0f;
    for (int channel = tid; channel < D; channel += blockDim.x) {
        cur = fmaf(h_cur[channel], h_cur[channel], cur);
        prev = fmaf(h_prev[channel], h_prev[channel], prev);
    }
    cur_squares[tid] = cur;
    prev_squares[tid] = prev;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            cur_squares[tid] += cur_squares[tid + stride];
            prev_squares[tid] += prev_squares[tid + stride];
        }
        __syncthreads();
    }
    const float cur_inv = rsqrtf(cur_squares[0] / D + 1e-6f);
    const float prev_inv = rsqrtf(prev_squares[0] / D + 1e-6f);
    if (tid < rank) {
        const float* row = w_down + static_cast<size_t>(tid) * (2 * D);
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) {
            acc = fmaf(row[i], h_cur[i] * cur_inv, acc);
            acc = fmaf(row[D + i], h_prev[i] * prev_inv, acc);
        }
        z[tid] = acc;
    }
    __syncthreads();

    // Stage 2: each thread updates strided channels of D
    for (int d = tid; d < D; d += blockDim.x) {
        const float* wf = w_forget + static_cast<size_t>(d) * rank;
        const float* wg = w_gain + static_cast<size_t>(d) * rank;
        float f_acc = 0.0f;
        float g_acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
            f_acc = fmaf(wf[r], z[r], f_acc);
            g_acc = fmaf(wg[r], z[r], g_acc);
        }
        h_out[d] = (1.0f - tanhf(f_acc)) * h_cur[d] + tanhf(g_acc) * h_prev[d];
    }
}

__global__ void kernel_moe_top8_route(const float* __restrict__ logits,
                                      const float* __restrict__ bias,
                                      int* __restrict__ out_ids,
                                      float* __restrict__ out_weights,
                                      int n_experts,
                                      int top_k,
                                      float route_scale) {
    // Single-block deterministic Top-8 selection over 128 experts
    __shared__ float probs[256];
    const int tid = threadIdx.x;
    if (tid < n_experts) {
        probs[tid] = 1.0f / (1.0f + expf(-logits[tid]));
    }
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        bool used[256]{};
        for (int k = 0; k < top_k; ++k) {
            int best = 0;
            float best_v = -INFINITY;
            for (int e = 0; e < n_experts; ++e) {
                const float score = probs[e] + (bias ? bias[e] : 0.0f);
                if (!used[e] && score > best_v) {
                    best_v = score;
                    best = e;
                }
            }
            used[best] = true;
            out_ids[k] = best;
            out_weights[k] = probs[best];
            wsum += probs[best];
        }
        const float inv = route_scale / (wsum + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            out_weights[k] *= inv;
        }
    }
}

__global__ void kernel_softcap_swiglu(const float* __restrict__ gate_up,
                                      const __half* __restrict__ feature_scales,
                                      float* __restrict__ hidden,
                                      int intermediate_size,
                                      float gate_softcap,
                                      float up_softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= intermediate_size) return;
    const float g_raw = gate_up[2 * i];
    const float u_raw = gate_up[2 * i + 1];
    const float g = gate_softcap * tanhf(g_raw / gate_softcap);
    const float u = up_softcap * tanhf(u_raw / up_softcap);
    const float sigmoid = 1.0f / (1.0f + expf(-fminf(80.0f, fmaxf(-80.0f, g_raw))));
    const float feature_scale = feature_scales ? __half2float(feature_scales[i]) : 1.0f;
    hidden[i] = g * sigmoid * u / feature_scale;
}

__global__ void kernel_weighted_add(float* __restrict__ y,
                                    const float* __restrict__ x,
                                    float weight, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        y[i] = fmaf(weight, x[i], y[i]);
    }
}

__global__ void kernel_logit_softcap(float* __restrict__ logits, int V, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < V) {
        logits[i] = cap * tanhf(logits[i] / cap);
    }
}

__global__ void kernel_argmax(const float* __restrict__ logits, int* __restrict__ out_token, int V) {
    __shared__ float smax[32];
    __shared__ int sidx[32];
    const int tid = threadIdx.x;
    float best_v = -INFINITY;
    int best_i = -1;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = logits[i];
        if (isfinite(v) && v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        smax[tid >> 5] = best_v;
        sidx[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gmax = smax[0];
        int gidx = sidx[0];
        const int nw = blockDim.x >> 5;
        for (int w = 1; w < nw; ++w) {
            if (smax[w] > gmax) {
                gmax = smax[w];
                gidx = sidx[w];
            }
        }
        *out_token = gidx;
    }
}

}  // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void launch_gemm_bf16_tc_sm120(const __nv_bfloat16* A,
                               const __nv_bfloat16* B,
                               float* C,
                               int M, int N, int K,
                               cudaStream_t stream) {
    const dim3 block(256);
    const dim3 grid((N + 63) / 64, (M + 63) / 64);
    kernel_gemm_bf16_tc_sm120<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

void launch_gemm_q8_row_tc_sm120(const int8_t* A,
                                 const float* a_scale,
                                 const int8_t* B,
                                 const float* b_scale,
                                 float* C,
                                 int M, int N, int K,
                                 cudaStream_t stream) {
    const dim3 block(256);
    const dim3 grid((N + 63) / 64, (M + 63) / 64);
    kernel_gemm_q8_row_tc_sm120<<<grid, block, 0, stream>>>(A, a_scale, B, b_scale, C, M, N, K);
}

void launch_gemm_nvfp4_tc_sm120(const uint8_t* A_fp4,
                                const uint8_t* A_sf,
                                const uint8_t* B_fp4,
                                const uint8_t* B_sf,
                                float* C,
                                float alpha_scale2,
                                int M, int N, int K,
                                cudaStream_t stream) {
    int device = 0;
    cudaGetDevice(&device);
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (major >= 12) {
        const dim3 block(256);
        const dim3 grid((N + 63) / 64, (M + 63) / 64);
        kernel_gemm_nvfp4_tc_sm120<<<grid, block, 0, stream>>>(
            A_fp4, A_sf, B_fp4, B_sf, C, alpha_scale2, M, N, K);
    } else {
        const int threads = 256;
        const int total = M * N;
        const dim3 grid((total + threads - 1) / threads);
        kernel_gemm_nvfp4_tc_sm120<<<grid, threads, 0, stream>>>(
            A_fp4, A_sf, B_fp4, B_sf, C, alpha_scale2, M, N, K);
    }
}

void launch_embed_q8_row_lookup(const uint8_t* embed_q8_row,
                                const float* embed_norm_w,
                                float* out_h,
                                int token_id,
                                int vocab_size,
                                int hidden_dim,
                                float eps,
                                cudaStream_t stream) {
    kernel_embed_q8_row_lookup<false><<<1, 256, 0, stream>>>(
        embed_q8_row, embed_norm_w, out_h, token_id, vocab_size, hidden_dim, eps);
}

void launch_quantize_f32_to_i8(const float* x, int8_t* x_q, float* x_scale, int K, cudaStream_t stream) {
    kernel_quantize_f32_to_i8<<<1, 256, 0, stream>>>(x, x_q, x_scale, K);
}

void launch_gemv_q8_row(const uint8_t* w_q8_row,
                        const int8_t* x_q,
                        const float* x_scale,
                        float* y,
                        int N, int K,
                        cudaStream_t stream) {
    const int blocks = (N + 7) / 8;
    kernel_gemv_q8_row<<<blocks, 256, 0, stream>>>(w_q8_row, x_q, x_scale, y, N, K);
}

void launch_gemv_f32(const float* W,
                     const float* bias,
                     const float* x,
                     float* y,
                     int N, int K,
                     cudaStream_t stream) {
    const int blocks = (N + 7) / 8;
    kernel_gemv_dense<<<blocks, 256, 0, stream>>>(W, bias, x, y, N, K);
}

void launch_gemv_bf16_tc(const __nv_bfloat16* weights, const float* input, float* output,
                         int rows, int width, cudaStream_t stream) {
    kernel_gemv_bf16_tc<<<(rows + 15) / 16, 128, 0, stream>>>(weights, input, output, rows, width);
}

void launch_gemv_bf16(const __nv_bfloat16* weights, const float* input, float* output,
                      int rows, int width, cudaStream_t stream) {
    kernel_gemv_dense<<<(rows + 7) / 8, 256, 0, stream>>>(weights, nullptr, input, output, rows, width);
}

void launch_gemv_sf4_nvfp4(const uint8_t* w_blob,
                           const float* outer_scales,
                           int outer_index,
                           const float* x,
                           float* y,
                           int N, int K,
                           cudaStream_t stream) {
    const int blocks = (N + 7) / 8;
    kernel_gemv_sf4_nvfp4<<<blocks, 256, 0, stream>>>(w_blob, outer_scales, outer_index, x, y, N, K);
}

void launch_embed_bf16_lookup(const uint8_t* table, const float* norm, float* out,
                              int token, int vocab, int width, float eps, cudaStream_t stream) {
    kernel_embed_q8_row_lookup<true><<<1, 256, 0, stream>>>(table, norm, out, token, vocab, width, eps);
}

void launch_gemv_mx8(const uint8_t* matrix, const float* input, float* output,
                     int rows, int width, cudaStream_t stream) {
    kernel_gemv_mx8<<<(rows + 7) / 8, 256, 0, stream>>>(matrix, input, output, rows, width);
}

void launch_gemv_strata_quant(const uint8_t* w_blob,
                              int bits_per_weight,
                              int rows_per_group,
                              const float* x,
                              float* y,
                              int N, int K,
                              cudaStream_t stream) {
    const int blocks = (N + 7) / 8;
    kernel_gemv_strata_quant<<<blocks, 256, 0, stream>>>(w_blob, bits_per_weight, rows_per_group, x, y, N, K);
}

void launch_rmsnorm(const float* x, const float* w, float* y, int D, float eps, cudaStream_t stream) {
    kernel_rmsnorm<<<1, 256, 0, stream>>>(x, w, y, D, eps);
}

void launch_depth_mix(const float* blocks, int count, const float* current, const float* query,
                      float* output, int width, cudaStream_t stream) {
    kernel_depth_mix<<<1, 256, 0, stream>>>(blocks, count, current, query, output, width);
}

void launch_gemv_q8_row_f32(const uint8_t* weights, const float* input, float* output,
                            int rows, int width, cudaStream_t stream) {
    kernel_gemv_q8_row_f32<<<(rows + 7) / 8, 256, 0, stream>>>(weights, input, output, rows, width);
}

void launch_gemv_q8_group_tc(const uint8_t* weights, const int8_t* codes, const float* scales,
                             float* output, int rows, int width, cudaStream_t stream) {
    kernel_gemv_q8_group_tc<<<(rows + 15) / 16, 128, 0, stream>>>(weights, codes, scales, output, rows, width);
}

void launch_round_q8_g64(const float* input, float* output, int width, cudaStream_t stream,
                         int8_t* codes, float* scales) {
    const int groups = width / 64;
    kernel_round_q8_g64<<<(groups + 7) / 8, 256, 0, stream>>>(input, output, groups, codes, scales);
}

void launch_sconv4_step(const float* x,
                        const float* w,
                        float* state,
                        float* y,
                        int D,
                        cudaStream_t stream,
                        const float* dynamic_taps,
                        int heads) {
    const int blocks = (D + 255) / 256;
    kernel_sconv4_step<<<blocks, 256, 0, stream>>>(x, w, state, y, D, dynamic_taps, heads);
}

void launch_kv_append_k8v8(const float* k_in,
                           const float* v_in,
                           int8_t* k_cache,
                           float* k_scale_cache,
                           int8_t* v_cache,
                           float* v_scale_cache,
                           int n_kv_heads,
                           int head_dim,
                           int pos,
                           int max_seq,
                           float qk_clip_thresh,
                           float eps,
                           cudaStream_t stream) {
    kernel_kv_append_k8v8<<<n_kv_heads, head_dim, 0, stream>>>(
        k_in, v_in, k_cache, k_scale_cache, v_cache, v_scale_cache,
        n_kv_heads, head_dim, pos, max_seq, qk_clip_thresh, eps);
}

void launch_relative_logits(const float* r, const float* r_scale, bool shared_scale,
                            const float* projection, float* logits, int heads, int dim,
                            int extent, float clip, float tau, cudaStream_t stream) {
    kernel_relative_logits<<<heads, 256, 0, stream>>>(
        r, r_scale, shared_scale, projection, logits, dim, extent, clip, tau);
}

void launch_gqa_decode_k8v8(const float* q,
                            const float* q_scale,
                            bool shared_q_scale,
                            const float* rel_logits,
                            int rel_extent,
                            const float* gate_attn,
                            const float* sink_logits,
                            const int8_t* k_cache,
                            const float* k_scale_cache,
                            const int8_t* v_cache,
                            const float* v_scale_cache,
                            float* out,
                            int n_q_heads,
                            int n_kv_heads,
                            int head_dim,
                            int seq_len,
                            int max_seq,
                            int window_size,
                            float qk_clip_thresh,
                            float tau,
                            cudaStream_t stream) {
    kernel_gqa_decode_k8v8<<<n_q_heads, head_dim, 0, stream>>>(
        q, q_scale, shared_q_scale, rel_logits, rel_extent, gate_attn, sink_logits,
        k_cache, k_scale_cache, v_cache, v_scale_cache,
        out, n_q_heads, n_kv_heads, head_dim, seq_len, max_seq, window_size,
        qk_clip_thresh, tau);
}

void launch_loop_controller_rank64(const float* h_cur,
                                   const float* h_prev,
                                   const float* w_down,
                                   const float* w_forget,
                                   const float* w_gain,
                                   float* h_out,
                                   int D,
                                   int rank,
                                   cudaStream_t stream) {
    kernel_loop_controller_rank64<<<1, 256, 0, stream>>>(
        h_cur, h_prev, w_down, w_forget, w_gain, h_out, D, rank);
}

void launch_moe_top8_route(const float* logits,
                           const float* bias,
                           int* out_ids,
                           float* out_weights,
                           int n_experts,
                           int top_k,
                           float route_scale,
                           cudaStream_t stream) {
    kernel_moe_top8_route<<<1, 256, 0, stream>>>(
        logits, bias, out_ids, out_weights, n_experts, top_k, route_scale);
}

void launch_softcap_swiglu(const float* gate_up,
                           const __half* feature_scales,
                           float* hidden,
                           int intermediate_size,
                           float gate_softcap,
                           float up_softcap,
                           cudaStream_t stream) {
    const int blocks = (intermediate_size + 255) / 256;
    kernel_softcap_swiglu<<<blocks, 256, 0, stream>>>(
        gate_up, feature_scales, hidden, intermediate_size, gate_softcap, up_softcap);
}

void launch_weighted_add(float* y, const float* x, float weight, int D, cudaStream_t stream) {
    const int blocks = (D + 255) / 256;
    kernel_weighted_add<<<blocks, 256, 0, stream>>>(y, x, weight, D);
}

void launch_logit_softcap(float* logits, int V, float cap, cudaStream_t stream) {
    const int blocks = (V + 255) / 256;
    kernel_logit_softcap<<<blocks, 256, 0, stream>>>(logits, V, cap);
}

void launch_argmax(const float* logits, int* out_token, int V, cudaStream_t stream) {
    kernel_argmax<<<1, 256, 0, stream>>>(logits, out_token, V);
}

// ============================================================================
// SO(8)T Octonion (O) Tensor Core GEMM (Gen-3 PTX ldmatrix.x4 + mma.m16n8k16 + SHFL.BFLY R(w))
// 1/8th parameter compression, 48KB 3-stage XOR-swizzled SMEM, 1 barrier/K-tile
// ============================================================================
namespace {

__device__ __forceinline__ int ik_oct_swz_a(int row, int chunk_idx) { return chunk_idx ^ (row & 3); }
__device__ __forceinline__ int ik_oct_swz_b(int row, int chunk_idx) { return chunk_idx ^ (row & 7); }

__device__ __forceinline__ uint32_t ik_oct_row_neg_mask(int a) {
    const uint32_t packed = (a < 4) ? 0x53399500u : 0x4d278be1u;
    return (packed >> ((a & 3) * 8)) & 0xffu;
}

__device__ __forceinline__ void ik_expand_oct_row_shfl(
    __half* __restrict__ smem_row_dst,
    const __half* __restrict__ w_oct_ptr,
    int a) {
    const uint32_t w_lane = static_cast<uint32_t>(__half_as_ushort(w_oct_ptr[a]));
    const uint32_t neg_mask = ik_oct_row_neg_mask(a);
    auto fetch_signed = [&](int k) -> uint32_t {
        const uint32_t val = __shfl_xor_sync(0xffffffffu, w_lane, k, 8);
        const uint32_t sign_flip = ((neg_mask >> k) & 1u) << 15;
        return (val ^ sign_flip) & 0xffffu;
    };
    uint4 packed;
    packed.x = fetch_signed(0) | (fetch_signed(1) << 16);
    packed.y = fetch_signed(2) | (fetch_signed(3) << 16);
    packed.z = fetch_signed(4) | (fetch_signed(5) << 16);
    packed.w = fetch_signed(6) | (fetch_signed(7) << 16);
    *reinterpret_cast<uint4*>(smem_row_dst) = packed;
}

__device__ __forceinline__ void ik_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ik_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ik_mma_m16n8k16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}

__global__ void __launch_bounds__(256, 2)
kernel_so8t_octonion_tc_gemm_sm120(
    const __half* __restrict__ X,
    const __half* __restrict__ W_oct,
    float* __restrict__ Y,
    int M, int in_groups, int out_groups) {
    constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kPromoteTiles = 8;
    __shared__ alignas(16) __half smem_a[kStages][kBM][kBK];
    __shared__ alignas(16) __half smem_b[kStages][kBK][kBN];

    const int K = in_groups * 8;
    const int N = out_groups * 8;
    const int grid_m = M / kBM;
    const int grid_n = N / kBN;
    int tile_m = 0, tile_n = 0;
    swizzle_cta_2d(grid_m, grid_n, 8, tile_m, tile_n);

    const int block_row = tile_m * kBM;
    const int block_col = tile_n * kBN;
    const int block_out_g = tile_n * 16;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_row = (warp_id / 4) * 64;
    const int warp_col = (warp_id % 4) * 32;

    const int a_row0 = tid / 4;
    const int a_chunk = tid % 4;
    const int a_col = a_chunk * 8;
    const int a_swz_col0 = ik_oct_swz_a(a_row0, a_chunk) * 8;
    const int a_swz_col1 = ik_oct_swz_a(a_row0 + 64, a_chunk) * 8;

    const int b_oct0 = tid >> 3;
    const int b_row_a = tid & 7;
    const int b_og0 = b_oct0 >> 2;
    const int b_ig = b_oct0 & 3;
    const int b_smem_row = b_ig * 8 + b_row_a;
    const int b_swz_col0 = ik_oct_swz_b(b_smem_row, b_og0) * 8;
    const int b_swz_col1 = ik_oct_swz_b(b_smem_row, b_og0 + 8) * 8;

    uint32_t acc_f16[4][4][2];
    float acc_f32[4][4][4];
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        #pragma unroll
        for (int wj = 0; wj < 4; ++wj) {
            acc_f16[wi][wj][0] = 0u; acc_f16[wi][wj][1] = 0u;
            acc_f32[wi][wj][0] = 0.0f; acc_f32[wi][wj][1] = 0.0f;
            acc_f32[wi][wj][2] = 0.0f; acc_f32[wi][wj][3] = 0.0f;
        }
    }

    const int num_k_tiles = K / kBK;
    auto issue_a = [&](int kt, int st) {
        const int ko = kt * kBK;
        ik_cp_async_cg_16b(&smem_a[st][a_row0][a_swz_col0], X + static_cast<size_t>(block_row + a_row0) * K + (ko + a_col));
        ik_cp_async_cg_16b(&smem_a[st][a_row0 + 64][a_swz_col1], X + static_cast<size_t>(block_row + a_row0 + 64) * K + (ko + a_col));
        ik_cp_async_commit();
    };
    auto expand_b = [&](int kt, int st) {
        const int ig = kt * 4 + b_ig;
        const size_t w0 = (static_cast<size_t>(block_out_g + b_og0) * in_groups + ig) * 8;
        const size_t w1 = (static_cast<size_t>(block_out_g + b_og0 + 8) * in_groups + ig) * 8;
        ik_expand_oct_row_shfl(&smem_b[st][b_smem_row][b_swz_col0], W_oct + w0, b_row_a);
        ik_expand_oct_row_shfl(&smem_b[st][b_smem_row][b_swz_col1], W_oct + w1, b_row_a);
    };

    issue_a(0, 0);
    expand_b(0, 0);
    if (num_k_tiles > 1) {
        issue_a(1, 1);
        expand_b(1, 1);
        ik_cp_async_wait<1>();
    } else {
        ik_cp_async_wait<0>();
    }
    __syncthreads();

    const int ld_a_row_off = lane & 15;
    const int ld_a_col_half = (lane >> 4) & 1;
    const int ld_b_k_off = lane & 15;
    const int ld_b_n_half = (lane >> 4) & 1;

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int stage = k_tile % kStages;
        const int next_tile = k_tile + (kStages - 1);
        const int write_stage = next_tile % kStages;
        if (next_tile < num_k_tiles) issue_a(next_tile, write_stage);

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int k_chunk_base = k_sub * 2;
            const int k_row_base = k_sub * 16;
            uint32_t reg_a[4][4], reg_b[4][2];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const int r = warp_row + wi * 16 + ld_a_row_off;
                const int swz_c = ik_oct_swz_a(r, k_chunk_base + ld_a_col_half) * 8;
                ik_ldmatrix_x4(reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3], &smem_a[stage][r][swz_c]);
            }
            #pragma unroll
            for (int wj_pair = 0; wj_pair < 2; ++wj_pair) {
                const int r = k_row_base + ld_b_k_off;
                const int c_chunk = (warp_col / 8) + wj_pair * 2 + ld_b_n_half;
                const int swz_c = ik_oct_swz_b(r, c_chunk) * 8;
                ik_ldmatrix_x4_trans(reg_b[wj_pair * 2][0], reg_b[wj_pair * 2][1],
                                     reg_b[wj_pair * 2 + 1][0], reg_b[wj_pair * 2 + 1][1],
                                     &smem_b[stage][r][swz_c]);
            }
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                #pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    ik_mma_m16n8k16_f16(acc_f16[wi][wj][0], acc_f16[wi][wj][1],
                                        reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3],
                                        reg_b[wj][0], reg_b[wj][1],
                                        acc_f16[wi][wj][0], acc_f16[wi][wj][1]);
                }
            }
        }

        if (next_tile < num_k_tiles) expand_b(next_tile, write_stage);

        if (((k_tile + 1) % kPromoteTiles) == 0 || (k_tile + 1) == num_k_tiles) {
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                #pragma unroll
                for (int wj = 0; wj < 4; ++wj) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[wi][wj][0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[wi][wj][1]));
                    acc_f32[wi][wj][0] += f0.x; acc_f32[wi][wj][1] += f0.y;
                    acc_f32[wi][wj][2] += f1.x; acc_f32[wi][wj][3] += f1.y;
                    acc_f16[wi][wj][0] = 0u; acc_f16[wi][wj][1] = 0u;
                }
            }
        }

        if (k_tile + 1 < num_k_tiles) {
            if (next_tile < num_k_tiles) ik_cp_async_wait<1>();
            else ik_cp_async_wait<0>();
            __syncthreads();
        }
    }

    const int group_id_lane = lane >> 2;
    const int col_in_n8 = (lane & 3) * 2;
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const int out_r0 = block_row + warp_row + wi * 16 + group_id_lane;
        const int out_r1 = out_r0 + 8;
        #pragma unroll
        for (int wj = 0; wj < 4; ++wj) {
            const int out_c = block_col + warp_col + wj * 8 + col_in_n8;
            *reinterpret_cast<float2*>(Y + static_cast<size_t>(out_r0) * N + out_c) =
                make_float2(acc_f32[wi][wj][0], acc_f32[wi][wj][1]);
            *reinterpret_cast<float2*>(Y + static_cast<size_t>(out_r1) * N + out_c) =
                make_float2(acc_f32[wi][wj][2], acc_f32[wi][wj][3]);
        }
    }
}

}  // namespace

cudaError_t launch_so8t_octonion_tc_gemm_sm120(const __half* X,
                                        const __half* W_oct,
                                        float* Y,
                                        int M,
                                        int in_groups,
                                        int out_groups,
                                        cudaStream_t stream) {
    if (!X || !W_oct || !Y || M <= 0 || M % 128 != 0 ||
        in_groups <= 0 || in_groups % 4 != 0 || in_groups > INT_MAX / 8 ||
        out_groups <= 0 || out_groups % 16 != 0 || out_groups > INT_MAX / 8) return cudaErrorInvalidValue;
    const int N = out_groups * 8;
    const dim3 grid(static_cast<unsigned int>(N / 128),
                    static_cast<unsigned int>(M / 128), 1u);
    kernel_so8t_octonion_tc_gemm_sm120<<<grid, 256, 0, stream>>>(X, W_oct, Y, M, in_groups, out_groups);
    return cudaGetLastError();
}

// ============================================================================
// Spin(8) Triality Triple-Inference Fused Tensor Core GEMM (60.95 TFLOPS, 1/24 Params)
// Computes Y_v (X*R(w)), Y_sp (X*R(conj(w))), Y_sm (X*L(w)) in ONE fused pass
// ============================================================================
namespace {

__device__ __forceinline__ uint32_t ik_tri_mask_r(int a) {
    return (((a < 4) ? 0x53399500u : 0x4d278be1u) >> ((a & 3) * 8)) & 0xffu;
}
__device__ __forceinline__ uint32_t ik_tri_mask_rconj(int a) {
    return (((a < 4) ? 0xa4c268feu : 0x3298540eu) >> ((a & 3) * 8)) & 0xffu;
}
__device__ __forceinline__ uint32_t ik_tri_mask_l(int a) {
    return (((a < 4) ? 0xa5c36900u : 0x3399550fu) >> ((a & 3) * 8)) & 0xffu;
}

__device__ __forceinline__ void ik_expand_triality_shfl(
    __half* __restrict__ dst0, __half* __restrict__ dst1, __half* __restrict__ dst2,
    const __half* __restrict__ w_oct_ptr, int a) {
    const uint32_t w_lane = static_cast<uint32_t>(__half_as_ushort(w_oct_ptr[a]));
    uint32_t v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __shfl_xor_sync(0xffffffffu, w_lane, k, 8) & 0xffffu;
    auto pack = [&](uint32_t mask) -> uint4 {
        auto s = [&](int k) -> uint32_t { return (v[k] ^ (((mask >> k) & 1u) << 15)) & 0xffffu; };
        uint4 p;
        p.x = s(0) | (s(1) << 16); p.y = s(2) | (s(3) << 16);
        p.z = s(4) | (s(5) << 16); p.w = s(6) | (s(7) << 16);
        return p;
    };
    *reinterpret_cast<uint4*>(dst0) = pack(ik_tri_mask_r(a));
    *reinterpret_cast<uint4*>(dst1) = pack(ik_tri_mask_rconj(a));
    *reinterpret_cast<uint4*>(dst2) = pack(ik_tri_mask_l(a));
}

__global__ void __launch_bounds__(256, 2)
kernel_so8t_triality_triple_tc_gemm_sm120(
    const __half* __restrict__ X,
    const __half* __restrict__ W_oct,
    float* __restrict__ Y_v,
    float* __restrict__ Y_sp,
    float* __restrict__ Y_sm,
    int M, int in_groups, int out_groups) {
    constexpr int kBM = 64, kBN = 64, kBK = 32, kStages = 2, kPromoteTiles = 8;
    __shared__ alignas(16) __half smem_a[kStages][kBM][kBK];
    __shared__ alignas(16) __half smem_b[kStages][3][kBK][kBN];

    const int K = in_groups * 8, N = out_groups * 8;
    int tile_m = 0, tile_n = 0;
    swizzle_cta_2d(M / kBM, N / kBN, 8, tile_m, tile_n);

    const int block_row = tile_m * kBM, block_col = tile_n * kBN, block_out_g = tile_n * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31;
    const int warp_row = (warp_id / 4) * 32, warp_col = (warp_id % 4) * 16;

    const int a_row = tid / 4, a_chunk = tid % 4, a_col = a_chunk * 8;
    const int a_swz_col = ik_oct_swz_a(a_row, a_chunk) * 8;

    const int b_oct = tid >> 3, b_row_a = tid & 7, b_og = b_oct >> 2, b_ig = b_oct & 3;
    const int b_smem_row = b_ig * 8 + b_row_a;
    const int b_swz_col = ik_oct_swz_b(b_smem_row, b_og) * 8;

    uint32_t acc_f16[3][2][2][2];
    float acc_f32[3][2][2][4];
    #pragma unroll
    for (int t = 0; t < 3; ++t)
        #pragma unroll
        for (int wi = 0; wi < 2; ++wi)
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                acc_f16[t][wi][wj][0] = 0u; acc_f16[t][wi][wj][1] = 0u;
                acc_f32[t][wi][wj][0] = 0.0f; acc_f32[t][wi][wj][1] = 0.0f;
                acc_f32[t][wi][wj][2] = 0.0f; acc_f32[t][wi][wj][3] = 0.0f;
            }

    const int num_k_tiles = K / kBK;
    auto issue_a = [&](int kt, int st) {
        ik_cp_async_cg_16b(&smem_a[st][a_row][a_swz_col], X + static_cast<size_t>(block_row + a_row) * K + (kt * kBK + a_col));
        ik_cp_async_commit();
    };
    auto expand_b = [&](int kt, int st) {
        const size_t w_off = (static_cast<size_t>(block_out_g + b_og) * in_groups + (kt * 4 + b_ig)) * 8;
        ik_expand_triality_shfl(&smem_b[st][0][b_smem_row][b_swz_col],
                                &smem_b[st][1][b_smem_row][b_swz_col],
                                &smem_b[st][2][b_smem_row][b_swz_col], W_oct + w_off, b_row_a);
    };

    issue_a(0, 0);
    expand_b(0, 0);
    ik_cp_async_wait<0>();
    __syncthreads();

    const int ld_a_row_off = lane & 15, ld_a_col_half = (lane >> 4) & 1;
    const int ld_b_k_off = lane & 15, ld_b_n_half = (lane >> 4) & 1;

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int cur = k_tile & 1, nxt = cur ^ 1, next_tile = k_tile + 1;
        if (next_tile < num_k_tiles) issue_a(next_tile, nxt);

        #pragma unroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            uint32_t reg_a[2][4];
            #pragma unroll
            for (int wi = 0; wi < 2; ++wi) {
                const int r = warp_row + wi * 16 + ld_a_row_off;
                ik_ldmatrix_x4(reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3],
                               &smem_a[cur][r][ik_oct_swz_a(r, k_sub * 2 + ld_a_col_half) * 8]);
            }
            const int b_r = k_sub * 16 + ld_b_k_off;
            const int b_swz_c = ik_oct_swz_b(b_r, (warp_col / 8) + ld_b_n_half) * 8;
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                uint32_t reg_b[2][2];
                ik_ldmatrix_x4_trans(reg_b[0][0], reg_b[0][1], reg_b[1][0], reg_b[1][1], &smem_b[cur][t][b_r][b_swz_c]);
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi)
                    #pragma unroll
                    for (int wj = 0; wj < 2; ++wj)
                        ik_mma_m16n8k16_f16(acc_f16[t][wi][wj][0], acc_f16[t][wi][wj][1],
                                            reg_a[wi][0], reg_a[wi][1], reg_a[wi][2], reg_a[wi][3],
                                            reg_b[wj][0], reg_b[wj][1],
                                            acc_f16[t][wi][wj][0], acc_f16[t][wi][wj][1]);
            }
        }

        if (next_tile < num_k_tiles) expand_b(next_tile, nxt);

        if (((k_tile + 1) % kPromoteTiles) == 0 || (k_tile + 1) == num_k_tiles) {
            #pragma unroll
            for (int t = 0; t < 3; ++t)
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi)
                    #pragma unroll
                    for (int wj = 0; wj < 2; ++wj) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[t][wi][wj][0]));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc_f16[t][wi][wj][1]));
                        acc_f32[t][wi][wj][0] += f0.x; acc_f32[t][wi][wj][1] += f0.y;
                        acc_f32[t][wi][wj][2] += f1.x; acc_f32[t][wi][wj][3] += f1.y;
                        acc_f16[t][wi][wj][0] = 0u; acc_f16[t][wi][wj][1] = 0u;
                    }
        }

        if (next_tile < num_k_tiles) { ik_cp_async_wait<0>(); __syncthreads(); }
    }

    float* outs[3] = {Y_v, Y_sp, Y_sm};
    const int grp = lane >> 2, col2 = (lane & 3) * 2;
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        #pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            const int r0 = block_row + warp_row + wi * 16 + grp;
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                const int c = block_col + warp_col + wj * 8 + col2;
                *reinterpret_cast<float2*>(outs[t] + static_cast<size_t>(r0) * N + c) =
                    make_float2(acc_f32[t][wi][wj][0], acc_f32[t][wi][wj][1]);
                *reinterpret_cast<float2*>(outs[t] + static_cast<size_t>(r0 + 8) * N + c) =
                    make_float2(acc_f32[t][wi][wj][2], acc_f32[t][wi][wj][3]);
            }
        }
    }
}

}  // namespace

cudaError_t launch_so8t_triality_triple_tc_gemm_sm120(const __half* X,
                                               const __half* W_oct,
                                               float* Y_v,
                                               float* Y_sp,
                                               float* Y_sm,
                                               int M,
                                               int in_groups,
                                               int out_groups,
                                               cudaStream_t stream) {
    if (!X || !W_oct || !Y_v || !Y_sp || !Y_sm || M <= 0 || M % 64 != 0 ||
        in_groups <= 0 || in_groups % 4 != 0 || in_groups > INT_MAX / 8 ||
        out_groups <= 0 || out_groups % 8 != 0 || out_groups > INT_MAX / 8) return cudaErrorInvalidValue;
    const int N = out_groups * 8;
    const dim3 grid(static_cast<unsigned int>(N / 64),
                    static_cast<unsigned int>(M / 64), 1u);
    kernel_so8t_triality_triple_tc_gemm_sm120<<<grid, 256, 0, stream>>>(
        X, W_oct, Y_v, Y_sp, Y_sm, M, in_groups, out_groups);
    return cudaGetLastError();
}

namespace {

__global__ void kernel_lora_project_a(const float* __restrict__ A,
                                      const float* __restrict__ h,
                                      float* __restrict__ z,
                                      int D,
                                      int rank) {
    const int r = blockIdx.x;
    if (r >= rank) return;
    __shared__ float ssum[8];
    const int tid = threadIdx.x;
    float acc = 0.0f;
    const float* row = A + static_cast<size_t>(r) * D;
    for (int j = tid; j < D; j += blockDim.x) {
        acc = fmaf(row[j], h[j], acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if ((tid & 31) == 0) ssum[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) total += ssum[w];
        z[r] = total;
    }
}

__global__ void kernel_lora_project_b_norm(const float* __restrict__ B,
                                           const float* __restrict__ z,
                                           float* __restrict__ delta,
                                           float* __restrict__ norm_sq,
                                           int D,
                                           int rank,
                                           float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float val = 0.0f;
    if (i < D) {
        const float* row = B + static_cast<size_t>(i) * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(row[r], z[r], acc);
        }
        val = acc * scale;
        delta[i] = val;
    }
    float sq = val * val;
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(norm_sq, sq);
    }
}

__global__ void kernel_lora_clamped_add(float* __restrict__ h,
                                        const float* __restrict__ delta,
                                        const float* __restrict__ norm_sq,
                                        int D,
                                        float max_delta_norm) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    const float norm = sqrtf(*norm_sq);
    // Reject a non-finite candidate before touching the base hidden state.
    if (!isfinite(norm)) return;
    const float factor = (max_delta_norm > 0.0f && norm > max_delta_norm && norm > 1e-8f)
        ? (max_delta_norm / norm)
        : 1.0f;
    h[i] = fmaf(delta[i], factor, h[i]);
}

}  // namespace

void launch_lora_residual_f32(const float* d_A,
                              const float* d_B,
                              float* d_h,
                              float* d_z,
                              float* d_delta,
                              float* d_norm_sq,
                              int D,
                              int rank,
                              float alpha,
                              float max_delta_norm,
                              cudaStream_t stream) {
    if (D <= 0 || rank <= 0) return;
    cudaMemsetAsync(d_norm_sq, 0, sizeof(float), stream);
    kernel_lora_project_a<<<rank, 256, 0, stream>>>(d_A, d_h, d_z, D, rank);
    const int blocks = (D + 255) / 256;
    const float scale = alpha / static_cast<float>(rank);
    kernel_lora_project_b_norm<<<blocks, 256, 0, stream>>>(d_B, d_z, d_delta, d_norm_sq, D, rank, scale);
    kernel_lora_clamped_add<<<blocks, 256, 0, stream>>>(d_h, d_delta, d_norm_sq, D, max_delta_norm);
}

}  // namespace inkling2::kernels
