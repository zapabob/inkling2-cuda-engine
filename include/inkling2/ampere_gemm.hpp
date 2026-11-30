#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace inkling2::kernels {

/// Full-rate GeForce Tensor Core GEMM ported from the verified
/// rtx3080-cuda135-kernels implementation (MIT licensed).
///
/// C[M, N] (FP32) = A[M, K] (FP16, row-major) * B[K, N] (FP16, row-major).
/// Inner K tiles accumulate in FP16 at full GeForce rate; partial sums are
/// promoted into FP32 master accumulators every 128 K elements so a large K
/// does not drift beyond FP16 precision.
///
/// Shape contract: M and N must be positive multiples of 64; K a positive
/// multiple of 32. Returns cudaErrorInvalidValue for null pointers or
/// unsupported shapes, otherwise cudaSuccess after enqueuing the launch.
cudaError_t launch_gemm_fp16acc_promoted_sm86(const __half* A,
                                              const __half* B,
                                              float* C,
                                              int M, int N, int K,
                                              cudaStream_t stream);

}  // namespace inkling2::kernels
