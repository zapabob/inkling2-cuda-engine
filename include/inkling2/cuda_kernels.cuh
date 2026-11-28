#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace inkling2::kernels {

// ============================================================================
// Blackwell sm_120a (CUDA 13.5) Native Tensor Core GEMM Kernels
// ============================================================================

/// BF16 Tensor Core GEMM via PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
/// Computes C[M, N] (FP32) = A[M, K] (BF16, row-major) * B[N, K]^T (BF16, row-major).
void launch_gemm_bf16_tc_sm120(const __nv_bfloat16* A,
                               const __nv_bfloat16* B,
                               float* C,
                               int M, int N, int K,
                               cudaStream_t stream);

/// INT8 Tensor Core GEMM via PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
/// with fused per-row FP32 dequantization scale for .strata Q8_ROW weights.
/// Computes C[M, N] (FP32) = (A_i8[M, K] * B_i8[N, K]^T) * (a_scale[M] * b_scale[N]).
void launch_gemm_q8_row_tc_sm120(const int8_t* A,
                                 const float* a_scale,
                                 const int8_t* B,
                                 const float* b_scale,
                                 float* C,
                                 int M, int N, int K,
                                 cudaStream_t stream);

/// Blackwell sm_120a Native NVFP4 (E2M1 + UE4M3 block-16 scale) Tensor Core GEMM
/// via PTX mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.
/// A_fp4: [M, K/2] packed E2M1, A_sf: [M, K/16] UE4M3
/// B_fp4: [N, K/2] packed E2M1, B_sf: [N, K/16] UE4M3
void launch_gemm_nvfp4_tc_sm120(const uint8_t* A_fp4,
                                const uint8_t* A_sf,
                                const uint8_t* B_fp4,
                                const uint8_t* B_sf,
                                float* C,
                                float alpha_scale2,
                                int M, int N, int K,
                                cudaStream_t stream);

// ============================================================================
// Decode (M=1) Memory-Bandwidth-Saturated GEMV Kernels
// ============================================================================

/// Q8_ROW token embedding lookup + optional RMSNorm (`model.llm.embed.weight` + `embed_norm`).
void launch_embed_q8_row_lookup(const uint8_t* embed_q8_row,
                                const float* embed_norm_w,
                                float* out_h,
                                int token_id,
                                int vocab_size,
                                int hidden_dim,
                                float eps,
                                cudaStream_t stream);

/// Quantize FP32 activation vector x[K] -> INT8 + FP32 scale for Q8_ROW GEMV/GEMM.
void launch_quantize_f32_to_i8(const float* x, int8_t* x_q, float* x_scale, int K, cudaStream_t stream);

/// Q8_ROW decode GEMV using __dp4a ([N] float scales followed by [N, K] int8).
void launch_gemv_q8_row(const uint8_t* w_q8_row,
                        const int8_t* x_q,
                        const float* x_scale,
                        float* y,
                        int N, int K,
                        cudaStream_t stream);

/// F32 decode GEMV: y[N] = W[N, K] * x[K] (+ optional bias[N]).
void launch_gemv_f32(const float* W,
                     const float* bias,
                     const float* x,
                     float* y,
                     int N, int K,
                     cudaStream_t stream);

/// BF16 decode GEMV with FP32 activations and accumulation.
void launch_gemv_bf16(const __nv_bfloat16* weights, const float* input, float* output,
                      int rows, int width, cudaStream_t stream);
/// BF16 MMA with high/residual activation columns. Width must be divisible by 16.
void launch_gemv_bf16_tc(const __nv_bfloat16* weights, const float* input, float* output,
                         int rows, int width, cudaStream_t stream);

/// SF4 decode GEMV with packed E2M1 weights, block scales and the expert's outer scale pair.
void launch_gemv_sf4_nvfp4(const uint8_t* w_blob,
                           const float* outer_scales,
                           int outer_index,
                           const float* x,
                           float* y,
                           int N, int K,
                           cudaStream_t stream);

/// Low-bit Strata quantized decode GEMV for S2_K / S3_K / S6_K expert & unembed tensors.
void launch_embed_bf16_lookup(const uint8_t* table, const float* norm, float* out,
                              int token, int vocab, int width, float eps, cudaStream_t stream);

void launch_gemv_mx8(const uint8_t* matrix, const float* input, float* output,
                     int rows, int width, cudaStream_t stream);

void launch_gemv_strata_quant(const uint8_t* w_blob,
                              int bits_per_weight,
                              int rows_per_group,
                              const float* x,
                              float* y,
                              int N, int K,
                              cudaStream_t stream);

// ============================================================================
// Inkling-2-Mini Architectural Kernels (Loop Core, SConv4, GQA+Sink, MoE)
// ============================================================================

void launch_rmsnorm(const float* x, const float* w, float* y, int D, float eps, cudaStream_t stream);

void launch_depth_mix(const float* blocks, int count, const float* current, const float* query,
                      float* output, int width, cudaStream_t stream);

void launch_gemv_q8_row_f32(const uint8_t* weights, const float* input, float* output,
                            int rows, int width, cudaStream_t stream);

void launch_gemv_q8_group_tc(const uint8_t* weights, const int8_t* codes, const float* scales,
                             float* output, int rows, int width, cudaStream_t stream);
void launch_round_q8_g64(const float* input, float* output, int width, cudaStream_t stream,
                         int8_t* codes = nullptr, float* scales = nullptr);

/// Causal depthwise short convolution (kernel_size = 4) single-token step with ring state update.
void launch_sconv4_step(const float* x,
                        const float* w,
                        float* state,  // [D, 3] previous 3 steps
                        float* y,
                        int D,
                        cudaStream_t stream,
                        const float* dynamic_taps = nullptr,
                        int heads = 0);

/// Q/K L2 clipping + Value RMSNorm (no gamma) + K8V8 KV cache append.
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
                           cudaStream_t stream);

/// Compute one learned relative logit table from the projected values for this token.
void launch_relative_logits(const float* r, const float* r_scale, bool shared_scale,
                            const float* projection, float* logits, int heads, int dim,
                            int extent, float clip, float tau, cudaStream_t stream);

/// Decode one token with the K8V8 cache, learned sink, gate and relative logits.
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
                            cudaStream_t stream);

/// Rank-64 Cross-Pass Loop Controller:
/// h_out = sigmoid(forget) * h_cur + sigmoid(gain) * h_prev_pass
/// where [forget, gain] = W_f/W_g * tanh(W_down * [h_cur, h_prev_pass]).
void launch_loop_controller_rank64(const float* h_cur,
                                   const float* h_prev,
                                   const float* w_down,    // [64, 4608]
                                   const float* w_forget,  // [2304, 64]
                                   const float* w_gain,    // [2304, 64]
                                   float* h_out,
                                   int D,
                                   int rank,
                                   cudaStream_t stream);

/// Top-8 MoE router from 128 router logits (route_scale = 8.0).
void launch_moe_top8_route(const float* logits,
                           const float* bias,
                           int* out_ids,
                           float* out_weights,
                           int n_experts,
                           int top_k,
                           float route_scale,
                           cudaStream_t stream);

/// Inkling SITU activation for interleaved gate and up values, with S_K feature compensation.
void launch_softcap_swiglu(const float* gate_up,
                           const __half* feature_scales,
                           float* hidden,
                           int intermediate_size,
                           float gate_softcap,
                           float up_softcap,
                           cudaStream_t stream);

/// Weighted residual add: y[i] += weight * x[i]
void launch_weighted_add(float* y, const float* x, float weight, int D, cudaStream_t stream);

/// Dynamic LoRA GPU residual injection (Neon Phase 6.1):
/// Computes z = A @ h, delta = (alpha / rank) * (B @ z), L2-clamps delta to max_delta_norm,
/// and adds in-place to h[0..D-1] on device without touching base weights W0.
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
                              cudaStream_t stream);

/// Final logit softcapping: y[i] = cap * tanh(x[i] / cap)
void launch_logit_softcap(float* logits, int V, float cap, cudaStream_t stream);

/// Argmax on device logits -> single int32 token id.
void launch_argmax(const float* logits, int* out_token, int V, cudaStream_t stream);

/// SO(8)T Octonion (O) Tensor Core GEMM (Gen-3 Direct PTX ldmatrix.x4 + mma.m16n8k16 + SHFL.BFLY R(w)).
/// Computes Y[M, 8*out_groups] (FP32) = OctonionMatMul(X[M, 8*in_groups] FP16, W_oct[out_groups, in_groups, 8] FP16)
/// with 1/8th parameter compression and 48KB 3-stage XOR-swizzled shared memory pipeline.
/// Requires M and N divisible by 128, K divisible by 32. Returns cudaErrorInvalidValue for unsupported shapes.
cudaError_t launch_so8t_octonion_tc_gemm_sm120(const __half* X,
                                        const __half* W_oct,
                                        float* Y,
                                        int M,
                                        int in_groups,
                                        int out_groups,
                                        cudaStream_t stream);

/// Spin(8) Triality Triple-Inference Fused Tensor Core GEMM (60.95 TFLOPS, 1/24 params):
/// Simultaneously computes Y_v (X*W), Y_sp (X*conj(W)), Y_sm (W*X) from ONE weight read
/// using 32 KiB zero-padding XOR 2-stage SMEM + direct PTX ldmatrix.x4 + mma.m16n8k16.
/// Requires M and N divisible by 64, K divisible by 32. Returns cudaErrorInvalidValue for unsupported shapes.
cudaError_t launch_so8t_triality_triple_tc_gemm_sm120(const __half* X,
                                               const __half* W_oct,
                                               float* Y_v,
                                               float* Y_sp,
                                               float* Y_sm,
                                               int M,
                                               int in_groups,
                                               int out_groups,
                                               cudaStream_t stream);

}  // namespace inkling2::kernels
