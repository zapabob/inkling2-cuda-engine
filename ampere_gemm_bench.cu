#include "inkling2/ampere_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    constexpr int M = 1024, N = 1024, K = 2048;
    std::vector<__half> hA(M * K), hB(K * N);
    std::vector<float> hC(M * N, 0.f), ref(M * N, 0.f);
    for (int i = 0; i < M * K; ++i)
        hA[i] = __float2half(float((i % 17) - 8) * 0.1f);
    for (int i = 0; i < K * N; ++i)
        hB[i] = __float2half(float((i % 13) - 6) * 0.1f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k)
                acc += double(__half2float(hA[m * K + k])) * double(__half2float(hB[k * N + n]));
            ref[m * N + n] = float(acc);
        }

    __half *dA = nullptr, *dB = nullptr;
    float* dC = nullptr;
    cudaMalloc(&dA, hA.size() * sizeof(__half));
    cudaMalloc(&dB, hB.size() * sizeof(__half));
    cudaMalloc(&dC, hC.size() * sizeof(float));
    cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    const auto launch = [&]() {
        cudaError_t status = inkling2::kernels::launch_gemm_fp16acc_promoted_sm86(dA, dB, dC, M, N, K, stream);
        if (status != cudaSuccess) {
            std::fprintf(stderr, "launch failed: %s\n", cudaGetErrorString(status));
            std::exit(3);
        }
    };
    launch();
    cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float worst = 0.f;
    for (size_t i = 0; i < hC.size(); ++i) worst = std::max(worst, std::fabs(hC[i] - ref[i]));

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0, stream);
    for (int r = 0; r < 20; ++r) launch();
    cudaEventRecord(t1, stream);
    cudaEventSynchronize(t1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, t0, t1);
    double tflops = 2.0 * M * N * K / (double(ms) * 1e6) / 20.0;
    std::printf("M=%d N=%d K=%d  gflops=%.2f  max_abs_err=%.6f\n", M, N, K, tflops * 1000.0, worst);
    return 0;
}
