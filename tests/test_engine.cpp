#include "inkling2/cuda_kernels.cuh"
#include "inkling2/engine.hpp"
#include "inkling2/logging.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

bool test_bf16_tensor_core_accuracy() {
    constexpr int M = 32, N = 16, K = 32;
    std::vector<__nv_bfloat16> hA(M * K), hB(N * K);
    std::vector<float> hC(M * N, 0.0f), hRef(M * N, 0.0f);

    for (int i = 0; i < M * K; ++i) hA[i] = __float2bfloat16(static_cast<float>((i % 7) - 3) * 0.25f);
    for (int i = 0; i < N * K; ++i) hB[i] = __float2bfloat16(static_cast<float>((i % 5) - 2) * 0.5f);

    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += __bfloat162float(hA[m * K + k]) * __bfloat162float(hB[n * K + k]);
            }
            hRef[m * N + n] = acc;
        }
    }

    __nv_bfloat16 *dA = nullptr, *dB = nullptr;
    float* dC = nullptr;
    cudaMalloc(&dA, hA.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&dB, hB.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&dC, hC.size() * sizeof(float));
    cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    inkling2::kernels::launch_gemm_bf16_tc_sm120(dA, dB, dC, M, N, K, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(dA); cudaFree(dB); cudaFree(dC);

    float max_err = 0.0f;
    for (size_t i = 0; i < hC.size(); ++i) {
        max_err = std::max(max_err, std::fabs(hC[i] - hRef[i]));
    }
    IK_LOG_INFO("Test", "BF16 sm_120a Tensor Core MMA max_abs_err=", max_err);
    return max_err < 1e-3f;
}

bool test_int8_tensor_core_accuracy() {
    constexpr int M = 32, N = 16, K = 64;
    std::vector<int8_t> hA(M * K), hB(N * K);
    std::vector<float> hSa(M, 0.125f), hSb(N, 0.25f), hC(M * N, 0.0f), hRef(M * N, 0.0f);

    for (int i = 0; i < M * K; ++i) hA[i] = static_cast<int8_t>((i % 9) - 4);
    for (int i = 0; i < N * K; ++i) hB[i] = static_cast<int8_t>((i % 7) - 3);

    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<int32_t>(hA[m * K + k]) * static_cast<int32_t>(hB[n * K + k]);
            }
            hRef[m * N + n] = static_cast<float>(acc) * hSa[m] * hSb[n];
        }
    }

    int8_t *dA = nullptr, *dB = nullptr;
    float *dSa = nullptr, *dSb = nullptr, *dC = nullptr;
    cudaMalloc(&dA, hA.size());
    cudaMalloc(&dB, hB.size());
    cudaMalloc(&dSa, hSa.size() * sizeof(float));
    cudaMalloc(&dSb, hSb.size() * sizeof(float));
    cudaMalloc(&dC, hC.size() * sizeof(float));
    cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dSa, hSa.data(), hSa.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dSb, hSb.data(), hSb.size() * sizeof(float), cudaMemcpyHostToDevice);

    inkling2::kernels::launch_gemm_q8_row_tc_sm120(dA, dSa, dB, dSb, dC, M, N, K, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(dA); cudaFree(dB); cudaFree(dSa); cudaFree(dSb); cudaFree(dC);

    float max_err = 0.0f;
    for (size_t i = 0; i < hC.size(); ++i) {
        max_err = std::max(max_err, std::fabs(hC[i] - hRef[i]));
    }
    IK_LOG_INFO("Test", "INT8 sm_120a Tensor Core MMA max_abs_err=", max_err);
    return max_err < 1e-4f;
}

bool test_nvfp4_tensor_core_smoke() {
    constexpr int M = 32, N = 16, K = 64;
    // E2M1 code 2 = 1.0f; packed byte 0x22 = (1.0, 1.0). UE4M3 0x38 = 1.0f (exp=7, man=0).
    // Expected dot product of 64 ones = 64.0f.
    uint8_t *dA = nullptr, *dAsf = nullptr, *dB = nullptr, *dBsf = nullptr;
    float* dC = nullptr;
    cudaMalloc(&dA, M * (K / 2));
    cudaMalloc(&dAsf, M * (K / 16));
    cudaMalloc(&dB, N * (K / 2));
    cudaMalloc(&dBsf, N * (K / 16));
    cudaMalloc(&dC, M * N * sizeof(float));

    cudaMemset(dA, 0x22, M * (K / 2));
    cudaMemset(dAsf, 0x38, M * (K / 16));
    cudaMemset(dB, 0x22, N * (K / 2));
    cudaMemset(dBsf, 0x38, N * (K / 16));

    inkling2::kernels::launch_gemm_nvfp4_tc_sm120(dA, dAsf, dB, dBsf, dC, 1.0f, M, N, K, nullptr);
    const cudaError_t ce = cudaDeviceSynchronize();

    std::vector<float> hC(M * N, 0.0f);
    cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(dA); cudaFree(dAsf); cudaFree(dB); cudaFree(dBsf); cudaFree(dC);

    float max_err = 0.0f;
    for (float v : hC) {
        max_err = std::max(max_err, std::fabs(v - 64.0f));
    }
    IK_LOG_INFO("Test", "NVFP4 sm_120a Tensor Core MMA (m16n8k64 block_scale) status=",
                cudaGetErrorString(ce), " C[0]=", hC[0], " max_abs_err=", max_err);
    return (ce == cudaSuccess) && (max_err < 1e-3f);
}

}  // namespace

int main() {
    inkling2::OsRuntime os;
    if (!os.initialize()) {
        IK_LOG_ERROR("Test", "OsRuntime init failed");
        return 1;
    }

    int failed = 0;
    if (!test_bf16_tensor_core_accuracy()) { IK_LOG_ERROR("Test", "FAIL: BF16 TC"); ++failed; }
    if (!test_int8_tensor_core_accuracy()) { IK_LOG_ERROR("Test", "FAIL: INT8 TC"); ++failed; }
    if (!test_nvfp4_tensor_core_smoke())   { IK_LOG_ERROR("Test", "FAIL: NVFP4 TC"); ++failed; }

    if (failed == 0) {
        IK_LOG_INFO("Test", "ALL CUDA 13.5 sm_120a TENSOR CORE TESTS PASSED!");
    }
    return failed;
}
