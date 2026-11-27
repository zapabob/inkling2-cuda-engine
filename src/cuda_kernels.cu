#include "inkling2/cuda_kernels.cuh"
#include "inkling2/strata_sk_codec.hpp"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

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

// E2M1 4-bit FP4 lookup table (NVFP4 standard)
__device__ __constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float decode_ue4m3(uint8_t b) {
    // Unsigned E4M3fn (bias = 7): sign bit stripped in NVFP4 block scale
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 0) {
        return ldexpf(static_cast<float>(man), -9);  // subnormal: man * 2^-9
    }
    return ldexpf(static_cast<float>(8u + man), static_cast<int>(exp) - 10);
}

// ============================================================================
// 1. Blackwell sm_120a Native BF16 Tensor Core GEMM (mma.sync m16n8k16)
// ============================================================================

__global__ void kernel_gemm_bf16_tc_sm120(const __nv_bfloat16* __restrict__ A,
                                          const __nv_bfloat16* __restrict__ B,
                                          float* __restrict__ C,
                                          int M, int N, int K) {
    // Each warp computes a 16x8 tile of C using native Blackwell BF16 Tensor Core MMA.
    // Block has 4 warps arranged as 2x2 -> 32x16 output tile per block.
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int block_row = blockIdx.y * 32 + warp_m * 16;
    const int block_col = blockIdx.x * 16 + warp_n * 8;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int group_id = lane_id >> 2;
    const int thread_in_group = lane_id & 3;

    for (int k0 = 0; k0 < K; k0 += 16) {
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        uint32_t b0 = 0, b1 = 0;

        const int r0 = block_row + group_id;
        const int r1 = block_row + group_id + 8;
        const int k_lo = k0 + thread_in_group * 2;
        const int k_hi = k0 + thread_in_group * 2 + 8;

        if (r0 < M && (k_lo + 1) < K) {
            a0 = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r0) * K + k_lo);
        }
        if (r1 < M && (k_lo + 1) < K) {
            a1 = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r1) * K + k_lo);
        }
        if (r0 < M && (k_hi + 1) < K) {
            a2 = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r0) * K + k_hi);
        }
        if (r1 < M && (k_hi + 1) < K) {
            a3 = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r1) * K + k_hi);
        }

        const int bn = block_col + group_id;
        if (bn < N && (k_lo + 1) < K) {
            b0 = *reinterpret_cast<const uint32_t*>(B + static_cast<size_t>(bn) * K + k_lo);
        }
        if (bn < N && (k_hi + 1) < K) {
            b1 = *reinterpret_cast<const uint32_t*>(B + static_cast<size_t>(bn) * K + k_hi);
        }

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1));
    }

    const int c_row0 = block_row + group_id;
    const int c_row1 = block_row + group_id + 8;
    const int c_col0 = block_col + thread_in_group * 2;
    const int c_col1 = c_col0 + 1;

    if (c_row0 < M && c_col0 < N) C[static_cast<size_t>(c_row0) * N + c_col0] = d0;
    if (c_row0 < M && c_col1 < N) C[static_cast<size_t>(c_row0) * N + c_col1] = d1;
    if (c_row1 < M && c_col0 < N) C[static_cast<size_t>(c_row1) * N + c_col0] = d2;
    if (c_row1 < M && c_col1 < N) C[static_cast<size_t>(c_row1) * N + c_col1] = d3;
}

// ============================================================================
// 2. Blackwell sm_120a Native INT8 Tensor Core GEMM (mma.sync m16n8k32)
// ============================================================================

__global__ void kernel_gemm_q8_row_tc_sm120(const int8_t* __restrict__ A,
                                            const float* __restrict__ a_scale,
                                            const int8_t* __restrict__ B,
                                            const float* __restrict__ b_scale,
                                            float* __restrict__ C,
                                            int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int block_row = blockIdx.y * 32 + warp_m * 16;
    const int block_col = blockIdx.x * 16 + warp_n * 8;

    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;

    const int group_id = lane_id >> 2;
    const int thread_in_group = lane_id & 3;

    for (int k0 = 0; k0 < K; k0 += 32) {
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        uint32_t b0 = 0, b1 = 0;

        const int r0 = block_row + group_id;
        const int r1 = block_row + group_id + 8;
        const int k_lo = k0 + thread_in_group * 4;
        const int k_hi = k0 + thread_in_group * 4 + 16;

        if (r0 < M && (k_lo + 3) < K) {
            a0 = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r0) * K + k_lo);
        }
        if (r1 < M && (k_lo + 3) < K) {
            a1 = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r1) * K + k_lo);
        }
        if (r0 < M && (k_hi + 3) < K) {
            a2 = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r0) * K + k_hi);
        }
        if (r1 < M && (k_hi + 3) < K) {
            a3 = *reinterpret_cast<const uint32_t*>(A + static_cast<size_t>(r1) * K + k_hi);
        }

        const int bn = block_col + group_id;
        if (bn < N && (k_lo + 3) < K) {
            b0 = *reinterpret_cast<const uint32_t*>(B + static_cast<size_t>(bn) * K + k_lo);
        }
        if (bn < N && (k_hi + 3) < K) {
            b1 = *reinterpret_cast<const uint32_t*>(B + static_cast<size_t>(bn) * K + k_hi);
        }

        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%0, %1, %2, %3};\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1));
    }

    const int c_row0 = block_row + group_id;
    const int c_row1 = block_row + group_id + 8;
    const int c_col0 = block_col + thread_in_group * 2;
    const int c_col1 = c_col0 + 1;

    const float sa0 = (c_row0 < M && a_scale) ? a_scale[c_row0] : 1.0f;
    const float sa1 = (c_row1 < M && a_scale) ? a_scale[c_row1] : 1.0f;
    const float sb0 = (c_col0 < N && b_scale) ? b_scale[c_col0] : 1.0f;
    const float sb1 = (c_col1 < N && b_scale) ? b_scale[c_col1] : 1.0f;

    if (c_row0 < M && c_col0 < N) C[static_cast<size_t>(c_row0) * N + c_col0] = static_cast<float>(d0) * sa0 * sb0;
    if (c_row0 < M && c_col1 < N) C[static_cast<size_t>(c_row0) * N + c_col1] = static_cast<float>(d1) * sa0 * sb1;
    if (c_row1 < M && c_col0 < N) C[static_cast<size_t>(c_row1) * N + c_col0] = static_cast<float>(d2) * sa1 * sb0;
    if (c_row1 < M && c_col1 < N) C[static_cast<size_t>(c_row1) * N + c_col1] = static_cast<float>(d3) * sa1 * sb1;
}

// ============================================================================
// 3. Blackwell sm_120a Native NVFP4 (E2M1 + UE4M3) Block-Scaled Tensor Core GEMM
// ============================================================================

__global__ void kernel_gemm_nvfp4_tc_sm120(const uint8_t* __restrict__ A_fp4,
                                           const uint8_t* __restrict__ A_sf,
                                           const uint8_t* __restrict__ B_fp4,
                                           const uint8_t* __restrict__ B_sf,
                                           float* __restrict__ C,
                                           float alpha_scale2,
                                           int M, int N, int K) {
    // Uses Blackwell sm_120a PTX mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X
    // Each warp computes a 16x8 FP32 tile from K=64 FP4 elements (4 UE4M3 block-16 scales per K-tile).
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int block_row = blockIdx.y * 32 + warp_m * 16;
    const int block_col = blockIdx.x * 16 + warp_n * 8;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int group_id = lane_id >> 2;
    const int thread_in_group = lane_id & 3;
    const int k_half = K >> 1;
    const int k_sf = K >> 4;

    for (int k0 = 0; k0 < K; k0 += 64) {
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        uint32_t b0 = 0, b1 = 0;
        uint32_t sfa = 0, sfb = 0;

        const int r0 = block_row + group_id;
        const int r1 = block_row + group_id + 8;
        const int kb_lo = (k0 >> 1) + thread_in_group * 4;
        const int kb_hi = (k0 >> 1) + thread_in_group * 4 + 16;

        if (r0 < M && (kb_lo + 3) < k_half) {
            a0 = *reinterpret_cast<const uint32_t*>(A_fp4 + static_cast<size_t>(r0) * k_half + kb_lo);
        }
        if (r1 < M && (kb_lo + 3) < k_half) {
            a1 = *reinterpret_cast<const uint32_t*>(A_fp4 + static_cast<size_t>(r1) * k_half + kb_lo);
        }
        if (r0 < M && (kb_hi + 3) < k_half) {
            a2 = *reinterpret_cast<const uint32_t*>(A_fp4 + static_cast<size_t>(r0) * k_half + kb_hi);
        }
        if (r1 < M && (kb_hi + 3) < k_half) {
            a3 = *reinterpret_cast<const uint32_t*>(A_fp4 + static_cast<size_t>(r1) * k_half + kb_hi);
        }

        const int bn = block_col + group_id;
        if (bn < N && (kb_lo + 3) < k_half) {
            b0 = *reinterpret_cast<const uint32_t*>(B_fp4 + static_cast<size_t>(bn) * k_half + kb_lo);
        }
        if (bn < N && (kb_hi + 3) < k_half) {
            b1 = *reinterpret_cast<const uint32_t*>(B_fp4 + static_cast<size_t>(bn) * k_half + kb_hi);
        }

        // Pack 4 UE4M3 block-16 scales for the 64-element K slice
        const int sf_k = k0 >> 4;
        const int sfa_row = block_row + (lane_id & 15);
        if (sfa_row < M && (sf_k + 3) < k_sf) {
            sfa = *reinterpret_cast<const uint32_t*>(A_sf + static_cast<size_t>(sfa_row) * k_sf + sf_k);
        }
        const int sfb_row = block_col + (lane_id & 7);
        if (sfb_row < N && (sf_k + 3) < k_sf) {
            sfb = *reinterpret_cast<const uint32_t*>(B_sf + static_cast<size_t>(sfb_row) * k_sf + sf_k);
        }

        const uint16_t bid = 0;
        const uint16_t tid = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%0, %1, %2, %3}, "
            "%10, {%11, %12}, "
            "%13, {%11, %12};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1),
              "r"(sfa), "h"(bid), "h"(tid), "r"(sfb));
    }

    const int c_row0 = block_row + group_id;
    const int c_row1 = block_row + group_id + 8;
    const int c_col0 = block_col + thread_in_group * 2;
    const int c_col1 = c_col0 + 1;

    if (c_row0 < M && c_col0 < N) C[static_cast<size_t>(c_row0) * N + c_col0] = d0 * alpha_scale2;
    if (c_row0 < M && c_col1 < N) C[static_cast<size_t>(c_row0) * N + c_col1] = d1 * alpha_scale2;
    if (c_row1 < M && c_col0 < N) C[static_cast<size_t>(c_row1) * N + c_col0] = d2 * alpha_scale2;
    if (c_row1 < M && c_col1 < N) C[static_cast<size_t>(c_row1) * N + c_col1] = d3 * alpha_scale2;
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

__global__ void kernel_gemv_q8_row_f32(const uint8_t* weights, const float* input,
                                       float* output, int rows, int width) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const auto* scales = reinterpret_cast<const float*>(weights);
    const auto* packed = reinterpret_cast<const int8_t*>(scales + rows) + static_cast<size_t>(row) * width;
    float total = 0.0f;
    for (int index = lane; index < width; index += 32) {
        total = fmaf(static_cast<float>(packed[index]), input[index], total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) output[row] = total * scales[row];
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
    // SF4 layout:
    //   [0 .. N*K/2): packed E2M1 nibbles (2 elements per byte)
    //   [N*K/2 .. N*K/2 + N*K/16): UE4M3 block-16 scales
    // The expert header holds the outer scale numerator and denominator for each projection.
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_in_block;
    if (row >= N) return;

    const size_t weight_bytes = static_cast<size_t>(N) * (K >> 1);
    const uint8_t* w_row = w_blob + static_cast<size_t>(row) * (K >> 1);
    const uint8_t* s_row = w_blob + weight_bytes + static_cast<size_t>(row) * (K >> 4);
    const float scale2 = outer_scales[outer_index] / outer_scales[outer_index + 1];

    const int n_blocks = K >> 4;  // 16 elements per block
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const float sc = decode_ue4m3(s_row[b]);
        const uint8_t* wb = w_row + b * 8;
        const float* xb = x + b * 16;
        float blk_sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t packed = wb[j];
            const float w0 = kE2M1Lut[packed & 0x0Fu];
            const float w1 = kE2M1Lut[packed >> 4];
            blk_sum = fmaf(w0, xb[2 * j], blk_sum);
            blk_sum = fmaf(w1, xb[2 * j + 1], blk_sum);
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
        const auto value = __nv_cvt_fp8_to_halfraw(matrix[start + column], __NV_E4M3);
        sum = fmaf(__half2float(__half(value)) * scale, input[column], sum);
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

    // Q L2 clipping
    __shared__ float sq[4];
    const int wid = d >> 5;
    const int lane = d & 31;
    float q_ss = warp_reduce_sum(qv_raw * qv_raw);
    if (lane == 0) sq[wid] = q_ss;
    __syncthreads();
    const float q_norm = sqrtf(sq[0] + sq[1] + sq[2] + sq[3]) + 1e-6f;
    __syncthreads();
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

    for (int t = start_pos; t < seq_len; ++t) {
        const int slot = window_size > 0 ? t % max_seq : t;
        const float k_val = static_cast<float>(kc_head[static_cast<size_t>(slot) * head_dim + d]) * ks_head[slot];
        float dot = warp_reduce_sum(qv * k_val);
        if (lane == 0) sq[wid] = dot;
        __syncthreads();
        const int distance = seq_len - 1 - t;
        const float bias = rel_logits && distance < rel_extent ? rel_logits[qh * rel_extent + distance] : 0.0f;
        const float score = sq[0] + sq[1] + sq[2] + sq[3] + bias;
        __syncthreads();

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
    const dim3 block(128);
    const dim3 grid((N + 15) / 16, (M + 31) / 32);
    kernel_gemm_bf16_tc_sm120<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

void launch_gemm_q8_row_tc_sm120(const int8_t* A,
                                 const float* a_scale,
                                 const int8_t* B,
                                 const float* b_scale,
                                 float* C,
                                 int M, int N, int K,
                                 cudaStream_t stream) {
    const dim3 block(128);
    const dim3 grid((N + 15) / 16, (M + 31) / 32);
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
    const dim3 block(128);
    const dim3 grid((N + 15) / 16, (M + 31) / 32);
    kernel_gemm_nvfp4_tc_sm120<<<grid, block, 0, stream>>>(A_fp4, A_sf, B_fp4, B_sf, C, alpha_scale2, M, N, K);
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

}  // namespace inkling2::kernels
