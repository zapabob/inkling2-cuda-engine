#include "inkling2/ampere_head.hpp"
#include "inkling2/ampere_gemm.hpp"
#include "../third_party/rtx3080/cuda_runtime_utils.hpp"
#include <limits>
#include "inkling2/lora_adapter.hpp"
#include "inkling2/cuda_kernels.cuh"
#include "inkling2/engine.hpp"
#include "inkling2/logging.hpp"
#include "inkling2/lora_adapter.hpp"
#include "inkling2/strata_sk_codec.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace {

// Check the routed lookup against the wire records in physical order, without loading the weights.
bool test_sq10_expert_directory(const char* model) {
    inkling2::StrataFile file;
    if (!file.open(model)) return false;
    const auto& directory = file.sections().at(3);
    const auto count = file.expert_table().size();
    const auto per_layer = static_cast<size_t>(file.config().n_routed_experts);
    const bool dir_ok = (file.layout() == inkling2::StrataLayout::Page16K)
        ? (directory.size >= count * 34 && directory.size - count * 34 < file.page_size())
        : (directory.size == count * 34);
    if (!count || !per_layer || directory.id != 3 || !(directory.flags & 1u) || !dir_ok) return false;
    std::vector<uint8_t> records(count * 32);
    std::vector<uint16_t> order(count);
    if (!file.reader().read_exact(directory.offset, records.data(), records.size()) ||
        !file.reader().read_exact(directory.offset + records.size(), order.data(), order.size() * sizeof(uint16_t))) return false;

    size_t reordered = 0;
    for (size_t slot = 0; slot < count; ++slot) {
        const auto* row = records.data() + 32 * slot;
        uint16_t id{};
        uint64_t offset{};
        std::memcpy(&id, row, sizeof(id));
        std::memcpy(&offset, row + 8, sizeof(offset));
        if (id >= per_layer) return false;
        const auto& expert = file.expert_entry(static_cast<int>(slot / per_layer), id);
        if (expert.offset_in_sec3 != offset || expert.priority_rank >= count ||
            order[expert.priority_rank] != slot) return false;
        if (id != slot % per_layer) ++reordered;
    }
    IK_LOG_INFO("Test", "Verified ", count, " routed experts, including ", reordered, " reordered records");
    return reordered != 0;
}

constexpr bool strata_codec_reference() {
    uint8_t s6[198]{};
    s6[2] = 255;
    s6[3] = 1;
    s6[6] = 0x2f;
    s6[134] = 0x0b;
    uint8_t s3[102]{};
    s3[2] = 255;
    s3[6] = 0x03;
    s3[70] = 0x01;
    uint8_t s2[70]{};
    s2[2] = 255;
    s2[6] = 0x03;
    return inkling2::sk::block_bytes(6) == 198
        && inkling2::sk::block_bytes(3) == 102
        && inkling2::sk::block_bytes(2) == 70
        && inkling2::sk::column_in_group(0, 1151, 1152, 2) == 1151
        && inkling2::sk::column_in_group(1, 0, 1152, 2) == 1152
        && inkling2::sk::column_in_group(2, 0, 1152, 2) == 0
        && inkling2::sk::weight(s6, 6, 0, 2.0f) == 63.0f
        && inkling2::sk::weight(s6, 6, 1, 2.0f) == 5.0f
        && inkling2::sk::weight(s6, 6, 64, 255.0f) < -31.4f
        && inkling2::sk::weight(s6, 6, 128, 2.0f) == 0.0f
        && inkling2::sk::weight(s3, 3, 0, 2.0f) == 7.0f
        && inkling2::sk::weight(s2, 2, 0, 2.0f) == 3.0f;
}
static_assert(strata_codec_reference());

// Probe the final logical positions directly. The global probe must read position
// zero. The local probe uses a relative bias to distinguish wrapped physical slots.
bool test_context_boundary(bool local) {
    constexpr int context = 131072, dim = 128;
    const int capacity = local ? 1024 : context;
    const int length = local ? context - 1 : context;
    const size_t bytes = static_cast<size_t>(capacity) * dim;
    int8_t *keys = nullptr, *values = nullptr;
    float *scales = nullptr, *query = nullptr, *out = nullptr, *bias = nullptr;
    bool ok = cudaMalloc(&keys, bytes) == cudaSuccess && cudaMalloc(&values, bytes) == cudaSuccess &&
              cudaMalloc(&scales, capacity * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&query, dim * sizeof(float)) == cudaSuccess && cudaMalloc(&out, dim * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&bias, sizeof(float)) == cudaSuccess;
    float result[dim]{};
    std::vector<float> ones(capacity, 1.0f);
    const float last_bias = 20.0f;
    if (ok) ok = cudaMemset(keys, 0, bytes) == cudaSuccess && cudaMemset(values, 0, bytes) == cudaSuccess &&
        cudaMemset(query, 0, dim * sizeof(float)) == cudaSuccess &&
        cudaMemcpy(scales, ones.data(), capacity * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(bias, &last_bias, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemset(values + (local ? ((length - 1) % capacity) * dim : 0), 64, dim) == cudaSuccess;
    if (ok) {
        inkling2::kernels::launch_gqa_decode_k8v8(query, nullptr, false, local ? bias : nullptr, local ? 1 : 0,
            nullptr, nullptr, keys, scales, values, scales, out, 1, 1, dim, length, capacity,
            local ? capacity : 0, 22.627417f, 1.0f, nullptr);
        ok = cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost) == cudaSuccess;
        const float expected = local ? 64.0f / (1.0f + (capacity - 1) * std::exp(-last_bias)) : 64.0f / length;
        for (float value : result) ok = ok && std::fabs(value - expected) < expected * 1e-5f;
    }
    cudaFree(bias); cudaFree(out); cudaFree(query); cudaFree(scales); cudaFree(values); cudaFree(keys);
    return ok;
}

bool test_bf16_decode_projection() {
    const __nv_bfloat16 weights[] = {
        __float2bfloat16(2.0f), __float2bfloat16(-0.5f),
        __float2bfloat16(-1.0f), __float2bfloat16(3.0f),
    };
    constexpr float input[] = {1.00390625f, 0.75f};
    __nv_bfloat16* d_weights = nullptr;
    float *d_input = nullptr, *d_output = nullptr;
    float output[2]{};
    const bool ready = cudaMalloc(&d_weights, sizeof(weights)) == cudaSuccess
        && cudaMalloc(&d_input, sizeof(input)) == cudaSuccess
        && cudaMalloc(&d_output, sizeof(output)) == cudaSuccess
        && cudaMemcpy(d_weights, weights, sizeof(weights), cudaMemcpyHostToDevice) == cudaSuccess
        && cudaMemcpy(d_input, input, sizeof(input), cudaMemcpyHostToDevice) == cudaSuccess;
    bool passed = false;
    if (ready) {
        inkling2::kernels::launch_gemv_bf16(d_weights, d_input, d_output, 2, 2, nullptr);
        passed = cudaMemcpy(output, d_output, sizeof(output), cudaMemcpyDeviceToHost) == cudaSuccess
            && output[0] == 1.6328125f && output[1] == 1.24609375f;
    }
    cudaFree(d_weights);
    cudaFree(d_input);
    cudaFree(d_output);
    return passed;
}

bool test_compensated_bf16_projection(int rows, int width) {
    std::vector<__nv_bfloat16> weights(static_cast<size_t>(rows) * width);
    std::vector<float> input(width), output(rows);
    std::vector<double> expected(rows);
    for (int k = 0; k < width; ++k) input[k] = std::sin(0.17f * k) + 0.0037f;
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < width; ++k) {
            const auto index = static_cast<size_t>(r) * width + k;
            weights[index] = __float2bfloat16(std::cos(0.23f * (r + 1) * k));
            expected[r] += static_cast<double>(__bfloat162float(weights[index])) * input[k];
        }
    }
    __nv_bfloat16* matrix = nullptr;
    float *x = nullptr, *y = nullptr;
    const size_t matrix_bytes = weights.size() * sizeof(*matrix);
    bool ok = cudaMalloc(&matrix, matrix_bytes) == cudaSuccess &&
              cudaMalloc(&x, width * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&y, rows * sizeof(float)) == cudaSuccess &&
              cudaMemcpy(matrix, weights.data(), matrix_bytes, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(x, input.data(), width * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        inkling2::kernels::launch_gemv_bf16_tc(matrix, x, y, rows, width, nullptr);
        ok = cudaMemcpy(output.data(), y, rows * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int r = 0; ok && r < rows; ++r)
            ok = std::fabs(output[r] - expected[r]) <= 0.0008 + 0.00002 * std::fabs(expected[r]);
    }
    cudaFree(y); cudaFree(x); cudaFree(matrix);
    return ok;
}

bool test_relative_logits() {
    constexpr float input[] = {3.0f, 4.0f};
    constexpr float projection[] = {1.0f, -1.0f, 2.0f, 1.0f};
    float *d_input = nullptr, *d_projection = nullptr, *d_output = nullptr;
    float output[2]{};
    const bool ready = cudaMalloc(&d_input, sizeof(input)) == cudaSuccess
        && cudaMalloc(&d_projection, sizeof(projection)) == cudaSuccess
        && cudaMalloc(&d_output, sizeof(output)) == cudaSuccess
        && cudaMemcpy(d_input, input, sizeof(input), cudaMemcpyHostToDevice) == cudaSuccess
        && cudaMemcpy(d_projection, projection, sizeof(projection), cudaMemcpyHostToDevice) == cudaSuccess;
    bool passed = false;
    if (ready) {
        inkling2::kernels::launch_relative_logits(d_input, nullptr, false, d_projection,
            d_output, 1, 2, 2, 2.5f, 2.0f, nullptr);
        passed = cudaMemcpy(output, d_output, sizeof(output), cudaMemcpyDeviceToHost) == cudaSuccess
            && std::fabs(output[0] - 11.0f) < 1e-4f && std::fabs(output[1] - 1.0f) < 1e-4f;
    }
    cudaFree(d_input);
    cudaFree(d_projection);
    cudaFree(d_output);
    return passed;
}

bool test_grouped_q8_tensor_core() {
    constexpr int rows = 19, width = 320;
    std::vector<uint8_t> weights(rows * sizeof(float) + rows * width);
    std::vector<float> input(width);
    std::vector<float> actual(rows), reference(rows);
    for (int j = 0; j < width; ++j) input[j] = (j % 23 - 11) * (j / 64 + 1) * 0.37f;
    for (int r = 0; r < rows; ++r) {
        const float scale = (r + 1) / 47.0f;
        std::memcpy(weights.data() + r * sizeof(float), &scale, sizeof(scale));
        for (int j = 0; j < width; ++j) {
            const auto q = static_cast<int8_t>((j * 5 + r * 13) % 197 - 98);
            weights[rows * sizeof(float) + r * width + j] = static_cast<uint8_t>(q);
        }
    }
    uint8_t* matrix = nullptr;
    float *x = nullptr, *rounded = nullptr, *out = nullptr, *scales = nullptr;
    int8_t* codes = nullptr;
    bool ok = cudaMalloc(&matrix, weights.size()) == cudaSuccess &&
              cudaMalloc(&x, width * sizeof(float)) == cudaSuccess && cudaMalloc(&rounded, width * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&out, rows * sizeof(float)) == cudaSuccess && cudaMalloc(&codes, width) == cudaSuccess &&
              cudaMalloc(&scales, width / 64 * sizeof(float)) == cudaSuccess &&
              cudaMemcpy(matrix, weights.data(), weights.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(x, input.data(), width * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        using namespace inkling2::kernels;
        launch_round_q8_g64(x, rounded, width, nullptr, codes, scales);
        launch_gemv_q8_row_f32(matrix, rounded, out, rows, width, nullptr);
        ok = cudaMemcpy(reference.data(), out, rows * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        launch_gemv_q8_group_tc(matrix, codes, scales, out, rows, width, nullptr);
        ok = ok && cudaMemcpy(actual.data(), out, rows * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        for (int r = 0; r < rows; ++r) {
            const float error = std::fabs(actual[r] - reference[r]);
            ok = ok && error <= 0.015f + 1e-5f * std::fabs(reference[r]);
        }
    }
    cudaFree(scales); cudaFree(codes); cudaFree(out); cudaFree(rounded); cudaFree(x); cudaFree(matrix);
    return ok;
}

bool test_q8_group_rounding() {
    float values[128]{};
    values[0] = 0.5f;
    values[63] = -2.0f;
    values[64] = 3.49f;
    values[127] = 127.0f;
    float* device = nullptr;
    if (cudaMalloc(&device, sizeof(values)) != cudaSuccess) return false;
    const bool copied = cudaMemcpy(device, values, sizeof(values), cudaMemcpyHostToDevice) == cudaSuccess;
    bool passed = false;
    if (copied) {
        inkling2::kernels::launch_round_q8_g64(device, device, 128, nullptr);
        passed = cudaMemcpy(values, device, sizeof(values), cudaMemcpyDeviceToHost) == cudaSuccess
            && std::fabs(values[0] - 64.0f / 127.0f) < 1e-6f
            && std::fabs(values[63] + 2.0f) < 1e-6f
            && values[64] == 3.0f && values[127] == 127.0f;
    }
    cudaFree(device);
    return passed;
}

bool test_bf16_tensor_core_accuracy(int M = 32, int N = 16, int K = 32) {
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

bool test_int8_tensor_core_accuracy(int M = 32, int N = 16, int K = 64) {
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

bool test_nvfp4_tensor_core_smoke(int M = 32, int N = 16, int K = 64) {
    // Packed 0x22 holds two E2M1 ones. Scale each row and K block
    // independently so a scale supplied by the wrong lane is observable.
    constexpr uint8_t scale_codes[] = {0x30, 0x38, 0x40};
    constexpr float scale_values[] = {0.5f, 1.0f, 2.0f};
    const int blocks = K / 16;
    std::vector<uint8_t> scale_a(M * blocks);
    std::vector<uint8_t> scale_b(N * blocks);
    for (int row = 0; row < M; ++row) {
        for (int k = 0; k < blocks; ++k) {
            scale_a[row * blocks + k] = scale_codes[(row + k) % 3];
        }
    }
    for (int col = 0; col < N; ++col) {
        for (int k = 0; k < blocks; ++k) {
            scale_b[col * blocks + k] = scale_codes[(col + 2 * k) % 3];
        }
    }
    uint8_t *dA = nullptr, *dAsf = nullptr, *dB = nullptr, *dBsf = nullptr;
    float* dC = nullptr;
    cudaMalloc(&dA, M * (K / 2));
    cudaMalloc(&dAsf, M * (K / 16));
    cudaMalloc(&dB, N * (K / 2));
    cudaMalloc(&dBsf, N * (K / 16));
    cudaMalloc(&dC, M * N * sizeof(float));

    cudaMemset(dA, 0x22, M * (K / 2));
    cudaMemcpy(dAsf, scale_a.data(), scale_a.size(), cudaMemcpyHostToDevice);
    cudaMemset(dB, 0x22, N * (K / 2));
    cudaMemcpy(dBsf, scale_b.data(), scale_b.size(), cudaMemcpyHostToDevice);

    inkling2::kernels::launch_gemm_nvfp4_tc_sm120(dA, dAsf, dB, dBsf, dC, 1.0f, M, N, K, nullptr);
    const cudaError_t ce = cudaDeviceSynchronize();

    std::vector<float> hC(M * N, 0.0f);
    cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(dA); cudaFree(dAsf); cudaFree(dB); cudaFree(dBsf); cudaFree(dC);

    float max_err = 0.0f;
    for (int row = 0; row < M; ++row) {
        for (int col = 0; col < N; ++col) {
            float expected = 0.0f;
            for (int k = 0; k < blocks; ++k) {
                expected += 16.0f * scale_values[(row + k) % 3] * scale_values[(col + 2 * k) % 3];
            }
            const float actual = hC[row * N + col];
            if (!std::isfinite(actual)) return false;
            max_err = std::max(max_err, std::fabs(actual - expected));
        }
    }
    IK_LOG_INFO("Test", "NVFP4 sm_120a Tensor Core MMA (m16n8k64 block_scale) status=",
                cudaGetErrorString(ce), " C[0]=", hC[0], " max_abs_err=", max_err);
    return (ce == cudaSuccess) && (max_err < 1e-3f);
}

bool test_so8t_octonion_tensor_core_accuracy() {
    constexpr int M = 128, in_groups = 16, out_groups = 16;  // 128 x 128 x 128
    constexpr int K = in_groups * 8, N = out_groups * 8;
    std::vector<__half> hX(M * K), hW(out_groups * in_groups * 8);
    std::vector<float> hY(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) {
        hX[i] = __float2half(static_cast<float>((i * 17) % 13 - 6) * 0.125f);
    }
    for (int i = 0; i < out_groups * in_groups * 8; ++i) {
        hW[i] = __float2half(static_cast<float>((i * 11) % 9 - 4) * 0.125f);
    }

    __half *dX = nullptr, *dW = nullptr;
    float* dY = nullptr;
    cudaMalloc(&dX, hX.size() * sizeof(__half));
    cudaMalloc(&dW, hW.size() * sizeof(__half));
    cudaMalloc(&dY, hY.size() * sizeof(float));
    cudaMemcpy(dX, hX.data(), hX.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(dW, hW.data(), hW.size() * sizeof(__half), cudaMemcpyHostToDevice);

    inkling2::kernels::launch_so8t_octonion_tc_gemm_sm120(dX, dW, dY, M, in_groups, out_groups, nullptr);
    const cudaError_t ce = cudaDeviceSynchronize();
    cudaMemcpy(hY.data(), dY, hY.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dX); cudaFree(dW); cudaFree(dY);

    // Exact FP64 CPU Cayley-Dickson octonion reference check on sampled rows
    static constexpr uint8_t kNegMask[8] = {0x00, 0x95, 0x39, 0x53, 0xe1, 0x8b, 0x27, 0x4d};
    float max_err = 0.0f;
    for (int r = 0; r < M; r += 17) {
        for (int og = 0; og < out_groups; ++og) {
            double acc[8] = {};
            for (int ig = 0; ig < in_groups; ++ig) {
                const __half* x8 = hX.data() + static_cast<size_t>(r) * K + ig * 8;
                const __half* w8 = hW.data() + (static_cast<size_t>(og) * in_groups + ig) * 8;
                for (int a = 0; a < 8; ++a) {
                    const double xa = static_cast<double>(__half2float(x8[a]));
                    for (int k = 0; k < 8; ++k) {
                        const double s = ((kNegMask[a] >> k) & 1u) ? -1.0 : 1.0;
                        acc[k] += xa * s * static_cast<double>(__half2float(w8[a ^ k]));
                    }
                }
            }
            for (int k = 0; k < 8; ++k) {
                const float got = hY[static_cast<size_t>(r) * N + og * 8 + k];
                max_err = std::max(max_err, std::fabs(got - static_cast<float>(acc[k])));
            }
        }
    }
    IK_LOG_INFO("Test", "SO(8)T Octonion sm_120a Tensor Core GEMM (1/8 params) status=",
                cudaGetErrorString(ce), " max_abs_err=", max_err);
    return (ce == cudaSuccess) && (max_err < 2e-2f);
}

bool test_so8t_triality_triple_tc_accuracy() {
    constexpr int M = 128, in_groups = 16, out_groups = 16;  // 128 x 128 x 128 x 3 outputs
    constexpr int K = in_groups * 8, N = out_groups * 8;
    std::vector<__half> hX(M * K), hW(out_groups * in_groups * 8);
    std::vector<float> hYv(M * N, 0.0f), hYsp(M * N, 0.0f), hYsm(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) hX[i] = __float2half(static_cast<float>((i * 19) % 13 - 6) * 0.125f);
    for (int i = 0; i < out_groups * in_groups * 8; ++i) hW[i] = __float2half(static_cast<float>((i * 7) % 9 - 4) * 0.125f);

    __half *dX = nullptr, *dW = nullptr;
    float *dYv = nullptr, *dYsp = nullptr, *dYsm = nullptr;
    cudaMalloc(&dX, hX.size() * sizeof(__half));
    cudaMalloc(&dW, hW.size() * sizeof(__half));
    cudaMalloc(&dYv, hYv.size() * sizeof(float));
    cudaMalloc(&dYsp, hYsp.size() * sizeof(float));
    cudaMalloc(&dYsm, hYsm.size() * sizeof(float));
    cudaMemcpy(dX, hX.data(), hX.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(dW, hW.data(), hW.size() * sizeof(__half), cudaMemcpyHostToDevice);

    inkling2::kernels::launch_so8t_triality_triple_tc_gemm_sm120(dX, dW, dYv, dYsp, dYsm, M, in_groups, out_groups, nullptr);
    const cudaError_t ce = cudaDeviceSynchronize();
    cudaMemcpy(hYv.data(), dYv, hYv.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hYsp.data(), dYsp, hYsp.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hYsm.data(), dYsm, hYsm.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dX); cudaFree(dW); cudaFree(dYv); cudaFree(dYsp); cudaFree(dYsm);

    static constexpr int kSign[8][8] = {
        { 1,-1,-1,-1,-1,-1,-1,-1}, { 1, 1,-1, 1,-1, 1, 1,-1},
        { 1, 1, 1,-1,-1,-1, 1, 1}, { 1,-1, 1, 1,-1, 1,-1, 1},
        { 1, 1, 1, 1, 1,-1,-1,-1}, { 1,-1, 1,-1, 1, 1, 1,-1},
        { 1,-1,-1, 1, 1,-1, 1, 1}, { 1, 1,-1,-1, 1, 1,-1, 1},
    };
    float max_err = 0.0f;
    for (int r = 0; r < M; r += 19) {
        for (int og = 0; og < out_groups; ++og) {
            double rv[8] = {}, rsp[8] = {}, rsm[8] = {};
            for (int ig = 0; ig < in_groups; ++ig) {
                double xv[8], wv[8], wc[8];
                for (int e = 0; e < 8; ++e) {
                    xv[e] = static_cast<double>(__half2float(hX[static_cast<size_t>(r) * K + ig * 8 + e]));
                    wv[e] = static_cast<double>(__half2float(hW[(static_cast<size_t>(og) * in_groups + ig) * 8 + e]));
                    wc[e] = (e == 0) ? wv[e] : -wv[e];
                }
                for (int c = 0; c < 8; ++c) {
                    for (int b = 0; b < 8; ++b) {
                        const double s = static_cast<double>(kSign[c][b]);
                        rv[c]  += s * xv[c ^ b] * wv[b];
                        rsp[c] += s * xv[c ^ b] * wc[b];
                        rsm[c] += s * wv[c ^ b] * xv[b];
                    }
                }
            }
            for (int c = 0; c < 8; ++c) {
                const size_t idx = static_cast<size_t>(r) * N + og * 8 + c;
                max_err = std::max(max_err, std::fabs(hYv[idx]  - static_cast<float>(rv[c])));
                max_err = std::max(max_err, std::fabs(hYsp[idx] - static_cast<float>(rsp[c])));
                max_err = std::max(max_err, std::fabs(hYsm[idx] - static_cast<float>(rsm[c])));
            }
        }
    }
    IK_LOG_INFO("Test", "Spin(8) Triality Triple TC GEMM (V8/S8+/S8-, 1/24 params) status=",
                cudaGetErrorString(ce), " max_abs_err=", max_err);
    return (ce == cudaSuccess) && (max_err < 2e-2f);
}

bool test_lora_adapter_interface() {
    inkling2::LoraAdapterManager mgr;
    constexpr uint32_t dim = 8;
    constexpr uint32_t rank = 2;
    std::string err;

    std::vector<float> a(rank * dim, 0.25f);
    std::vector<float> b(dim * rank, 0.5f);
    if (!mgr.load_adapter_memory(dim, rank, 2.0f, 1, a, b, err)) {
        IK_LOG_ERROR("Test", "LoRA load_adapter_memory failed: ", err);
        return false;
    }
    if (!mgr.validate_adapter(dim, err)) {
        IK_LOG_ERROR("Test", "LoRA validate_adapter failed: ", err);
        return false;
    }

    // Inactive adapter must leave base output bit-identical.
    const float x[dim] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float y_inactive[dim] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    mgr.apply_residual(x, y_inactive, dim);
    for (float v : y_inactive) {
        if (v != 2.0f) return false;
    }

    // Active adapter applies W_effective residual on both host reference and GPU device kernel.
    if (!mgr.activate_adapter(dim, err)) return false;
    if (!mgr.adapter_status().device_ready) return false;
    float y_active[dim] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    mgr.apply_residual(x, y_active, dim, 100.0f);
    if (std::fabs(y_active[0] - 4.0f) > 1e-4f) return false;

    float* d_h = nullptr;
    float h_gpu_in[dim] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float h_gpu_out[dim]{};
    bool gpu_ok = cudaMalloc(&d_h, dim * sizeof(float)) == cudaSuccess
        && cudaMemcpy(d_h, h_gpu_in, dim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (gpu_ok) {
        mgr.apply_residual_device(d_h, dim, nullptr, 100.0f);
        gpu_ok = cudaDeviceSynchronize() == cudaSuccess
            && cudaMemcpy(h_gpu_out, d_h, dim * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    if (d_h) cudaFree(d_h);
    // Expected on GPU: h_in (1.0) + delta (2.0) = 3.0
    if (!gpu_ok || std::fabs(h_gpu_out[0] - 3.0f) > 1e-4f) {
        IK_LOG_ERROR("Test", "LoRA GPU kernel residual mismatch: got=", h_gpu_out[0]);
        return false;
    }

    mgr.deactivate_adapter();
    if (mgr.adapter_status().active || mgr.adapter_status().device_ready) return false;
    if (!mgr.rollback_adapter(err) || !mgr.adapter_status().device_ready) return false;

    IK_LOG_INFO("Test", "Dynamic LoRA GPU kernel + adapter interface verified (host/GPU match, rollback OK)");
    return true;
}

bool test_strata_header_layouts() {
    auto write_u16 = [](uint8_t* p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); };
    auto write_u32 = [](uint8_t* p, uint32_t v) { std::memcpy(p, &v, sizeof(v)); };
    auto write_u64 = [](uint8_t* p, uint64_t v) { std::memcpy(p, &v, sizeof(v)); };
    auto write_sec = [&](uint8_t* frame, size_t table_off, uint32_t idx, uint64_t off, uint64_t sz, uint32_t flags) {
        uint8_t* p = frame + table_off + static_cast<size_t>(idx) * 64;
        write_u64(p + 0, off);
        write_u64(p + 8, sz);
        write_u32(p + 48, idx);
        write_u32(p + 52, flags);
    };

    // 1. Classic 4 KiB layout at 0x10
    {
        std::vector<uint8_t> hdr(4096, 0);
        std::memcpy(hdr.data(), "STRATA\0\1", 8);
        write_u16(hdr.data() + 8, 1);
        write_u16(hdr.data() + 12, 1);
        write_u16(hdr.data() + 14, 6);
        write_sec(hdr.data(), 0x10, 0, 4096, 8192, 0);
        write_sec(hdr.data(), 0x10, 1, 16384, 65536, 0);
        write_sec(hdr.data(), 0x10, 2, 0, 0, 0);
        write_sec(hdr.data(), 0x10, 3, 81920, 104448, 1);
        write_sec(hdr.data(), 0x10, 4, 188416, 4096, 0);
        write_sec(hdr.data(), 0x10, 5, 0, 0, 0);

        inkling2::StrataHeaderInfo info{};
        std::string err;
        if (!inkling2::parse_strata_header_frame(hdr.data(), hdr.size(), 192512, info, err)) {
            IK_LOG_ERROR("Test", "4 KiB header parse failed: ", err);
            return false;
        }
        if (info.layout != inkling2::StrataLayout::Page4K || info.page_size != 4096 ||
            info.section_table_offset != 0x10 || info.sections[0].offset != 4096) {
            return false;
        }
    }

    // 2. SQv2 16 KiB layout at 0x20 (exact geometry of Inkling-2-Mini-SQv2-20-CHiPS.strata)
    {
        std::vector<uint8_t> hdr(4096, 0);
        std::memcpy(hdr.data(), "STRATA\0\1", 8);
        write_u16(hdr.data() + 8, 1);
        write_u16(hdr.data() + 12, 1);
        write_u16(hdr.data() + 14, 6);
        write_u16(hdr.data() + 0x10, 0);
        write_sec(hdr.data(), 0x20, 0, 19374751744ULL, 10699ULL, 0);
        write_sec(hdr.data(), 0x20, 1, 16384ULL, 3671130112ULL, 0);
        write_sec(hdr.data(), 0x20, 2, 0ULL, 0ULL, 0);
        write_sec(hdr.data(), 0x20, 3, 19374620672ULL, 114688ULL, 1);
        write_sec(hdr.data(), 0x20, 4, 3671146496ULL, 15703474176ULL, 0);
        write_sec(hdr.data(), 0x20, 5, 19374735360ULL, 383ULL, 0);

        inkling2::StrataHeaderInfo info{};
        std::string err;
        if (!inkling2::parse_strata_header_frame(hdr.data(), hdr.size(), 19374768128ULL, info, err)) {
            IK_LOG_ERROR("Test", "16 KiB SQv2 header parse failed: ", err);
            return false;
        }
        if (info.layout != inkling2::StrataLayout::Page16K || info.page_size != 16384 ||
            info.section_table_offset != 0x20 || info.sections[0].offset != 19374751744ULL ||
            info.sections[1].offset != 16384ULL || info.sections[3].size != 114688ULL) {
            return false;
        }
    }

    // 3. Reject overlapping sections in 16 KiB layout
    {
        std::vector<uint8_t> hdr(4096, 0);
        std::memcpy(hdr.data(), "STRATA\0\1", 8);
        write_u16(hdr.data() + 8, 1);
        write_u16(hdr.data() + 14, 6);
        write_sec(hdr.data(), 0x20, 0, 16384, 32768, 0);
        write_sec(hdr.data(), 0x20, 1, 32768, 16384, 0);
        write_sec(hdr.data(), 0x20, 2, 0, 0, 0);
        write_sec(hdr.data(), 0x20, 3, 0, 0, 0);
        write_sec(hdr.data(), 0x20, 4, 0, 0, 0);
        write_sec(hdr.data(), 0x20, 5, 0, 0, 0);

        inkling2::StrataHeaderInfo info{};
        std::string err;
        if (inkling2::parse_strata_header_frame(hdr.data(), hdr.size(), 65536, info, err)) {
            IK_LOG_ERROR("Test", "Overlapping 16 KiB header should have been rejected");
            return false;
        }
    }

    IK_LOG_INFO("Test", "Dual .strata header layouts (4 KiB + 16 KiB SQv2) verified");
    return true;
}

}  // namespace

bool test_lora_adapter_interface() {
    inkling2::LoraAdapterManager mgr;
    constexpr uint32_t dim = 8;
    constexpr uint32_t rank = 2;
    std::string err;

    std::vector<float> a(rank * dim, 0.25f);
    std::vector<float> b(dim * rank, 0.5f);
    if (!mgr.load_adapter_memory(dim, rank, 2.0f, 1, a, b, err)) {
        IK_LOG_ERROR("Test", "LoRA load_adapter_memory failed: ", err);
        return false;
    }
    if (mgr.activate_adapter(0, err) || mgr.adapter_status().active) return false;
    if (!mgr.validate_adapter(dim, err)) {
        IK_LOG_ERROR("Test", "LoRA validate_adapter failed: ", err);
        return false;
    }

    // Inactive adapter must leave base output bit-identical.
    const float x[dim] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float y_inactive[dim] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    mgr.apply_residual(x, y_inactive, dim);
    for (float v : y_inactive) {
        if (v != 2.0f) return false;
    }

    // Active adapter applies W_effective residual on both host reference and GPU device kernel.
    if (!mgr.activate_adapter(dim, err)) return false;
    if (!mgr.adapter_status().device_ready) return false;
    float y_active[dim] = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
    mgr.apply_residual(x, y_active, dim, 100.0f);
    if (std::fabs(y_active[0] - 4.0f) > 1e-4f) return false;

    float* d_h = nullptr;
    float h_gpu_in[dim] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float h_gpu_out[dim]{};
    bool gpu_ok = cudaMalloc(&d_h, dim * sizeof(float)) == cudaSuccess
        && cudaMemcpy(d_h, h_gpu_in, dim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (gpu_ok) {
        mgr.apply_residual_device(d_h, dim, nullptr, 100.0f);
        gpu_ok = cudaDeviceSynchronize() == cudaSuccess
            && cudaMemcpy(h_gpu_out, d_h, dim * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    if (d_h) cudaFree(d_h);
    // Expected on GPU: h_in (1.0) + delta (2.0) = 3.0
    if (!gpu_ok || std::fabs(h_gpu_out[0] - 3.0f) > 1e-4f) {
        IK_LOG_ERROR("Test", "LoRA GPU kernel residual mismatch: got=", h_gpu_out[0]);
        return false;
    }

    // Validation rejection must retain the previous active device allocation.
    if (mgr.activate_adapter(dim + 1, err) || !mgr.adapter_status().device_ready) return false;
    auto invalid_a = a;
    invalid_a[0] = std::numeric_limits<float>::quiet_NaN();
    if (mgr.load_adapter_memory(dim, rank, 2.0f, 2, invalid_a, b, err)
        || !mgr.adapter_status().device_ready) return false;

    mgr.deactivate_adapter();
    if (mgr.adapter_status().active || mgr.adapter_status().device_ready) return false;
    if (!mgr.rollback_adapter(err) || !mgr.adapter_status().device_ready) return false;

    IK_LOG_INFO("Test", "Dynamic LoRA GPU kernel + adapter interface verified (host/GPU match, rollback OK)");
    return true;
}

bool test_lora_odd_dimension_and_clamp() {
    constexpr uint32_t dim = 257;
    constexpr uint32_t rank = 3;
    std::vector<float> a(dim * rank), b(dim * rank), input(dim);
    for (uint32_t i = 0; i < dim; ++i) {
        input[i] = static_cast<float>(i % 13) * 0.05f;
        for (uint32_t r = 0; r < rank; ++r) {
            a[r * dim + i] = static_cast<float>((i + r) % 7) * 0.01f;
            b[i * rank + r] = static_cast<float>((i + 2 * r) % 11) * 0.02f;
        }
    }
    inkling2::LoraAdapterManager mgr;
    std::string err;
    if (!mgr.load_adapter_memory(dim, rank, 3.0f, 1, a, b, err)
        || !mgr.activate_adapter(dim, err)) return false;
    auto expected = input;
    mgr.apply_residual(input.data(), expected.data(), dim, 0.25f);
    float* device = nullptr;
    if (cudaMalloc(&device, dim * sizeof(float)) != cudaSuccess) return false;
    auto actual = input;
    bool ok = cudaMemcpy(device, input.data(), dim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        mgr.apply_residual_device(device, dim, nullptr, 0.25f);
        ok = cudaDeviceSynchronize() == cudaSuccess
            && cudaMemcpy(actual.data(), device, dim * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    for (uint32_t i = 0; i < dim; ++i) {
        ok = ok && std::isfinite(actual[i]) && std::fabs(actual[i] - expected[i]) <= 1e-5f;
    }
    // Finite file values can still overflow arithmetic. Reject the complete
    // candidate residual before modifying any element of the hidden state.
    std::fill(a.begin(), a.end(), std::numeric_limits<float>::max());
    std::fill(b.begin(), b.end(), std::numeric_limits<float>::max());
    ok = ok && mgr.load_adapter_memory(dim, rank, 3.0f, 2, a, b, err)
        && mgr.activate_adapter(dim, err);
    expected = input;
    mgr.apply_residual(input.data(), expected.data(), dim, 0.25f);
    if (ok) {
        ok = cudaMemcpy(device, input.data(), dim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        mgr.apply_residual_device(device, dim, nullptr, 0.25f);
        ok = ok && cudaDeviceSynchronize() == cudaSuccess
            && cudaMemcpy(actual.data(), device, dim * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
    cudaFree(device);
    return ok && expected == input && actual == input;
}

bool test_strata_header_layouts() {
    auto write_u16 = [](uint8_t* p, uint16_t v) { std::memcpy(p, &v, sizeof(v)); };
    auto write_u32 = [](uint8_t* p, uint32_t v) { std::memcpy(p, &v, sizeof(v)); };
    auto write_u64 = [](uint8_t* p, uint64_t v) { std::memcpy(p, &v, sizeof(v)); };
    auto write_sec = [&](uint8_t* frame, size_t table_off, uint32_t idx, uint64_t off, uint64_t sz, uint32_t flags) {
        uint8_t* p = frame + table_off + static_cast<size_t>(idx) * 64;
        write_u64(p + 0, off);
        write_u64(p + 8, sz);
        write_u32(p + 48, idx);
        write_u32(p + 52, flags);
    };

    // 1. Classic 4 KiB layout at 0x10
    {
        std::vector<uint8_t> hdr(4096, 0);
        std::memcpy(hdr.data(), "STRATA\0\1", 8);
        write_u16(hdr.data() + 8, 1);
        write_u16(hdr.data() + 12, 1);
        write_u16(hdr.data() + 14, 6);
        write_sec(hdr.data(), 0x10, 0, 4096, 8192, 0);
        write_sec(hdr.data(), 0x10, 1, 16384, 65536, 0);
        write_sec(hdr.data(), 0x10, 2, 0, 0, 0);
        write_sec(hdr.data(), 0x10, 3, 81920, 104448, 1);
        write_sec(hdr.data(), 0x10, 4, 188416, 4096, 0);
        write_sec(hdr.data(), 0x10, 5, 0, 0, 0);

        inkling2::StrataHeaderInfo info{};
        std::string err;
        if (!inkling2::parse_strata_header_frame(hdr.data(), hdr.size(), 192512, info, err)) {
            IK_LOG_ERROR("Test", "4 KiB header parse failed: ", err);
            return false;
        }
        if (info.layout != inkling2::StrataLayout::Page4K || info.page_size != 4096 ||
            info.section_table_offset != 0x10 || info.sections[0].offset != 4096) {
            return false;
        }
    }

    // 2. SQv2 16 KiB layout at 0x20 (exact geometry of Inkling-2-Mini-SQv2-20-CHiPS.strata)
    {
        std::vector<uint8_t> hdr(4096, 0);
        std::memcpy(hdr.data(), "STRATA\0\1", 8);
        write_u16(hdr.data() + 8, 1);
        write_u16(hdr.data() + 12, 1);
        write_u16(hdr.data() + 14, 6);
        write_u16(hdr.data() + 0x10, 0);
        write_sec(hdr.data(), 0x20, 0, 19374751744ULL, 10699ULL, 0);
        write_sec(hdr.data(), 0x20, 1, 16384ULL, 3671130112ULL, 0);
        write_sec(hdr.data(), 0x20, 2, 0ULL, 0ULL, 0);
        write_sec(hdr.data(), 0x20, 3, 19374620672ULL, 114688ULL, 1);
        write_sec(hdr.data(), 0x20, 4, 3671146496ULL, 15703474176ULL, 0);
        write_sec(hdr.data(), 0x20, 5, 19374735360ULL, 383ULL, 0);

        inkling2::StrataHeaderInfo info{};
        std::string err;
        if (!inkling2::parse_strata_header_frame(hdr.data(), hdr.size(), 19374768128ULL, info, err)) {
            IK_LOG_ERROR("Test", "16 KiB SQv2 header parse failed: ", err);
            return false;
        }
        if (info.layout != inkling2::StrataLayout::Page16K || info.page_size != 16384 ||
            info.section_table_offset != 0x20 || info.sections[0].offset != 19374751744ULL ||
            info.sections[1].offset != 16384ULL || info.sections[3].size != 114688ULL) {
            return false;
        }
    }

    // 3. Reject overlapping sections in 16 KiB layout
    {
        std::vector<uint8_t> hdr(4096, 0);
        std::memcpy(hdr.data(), "STRATA\0\1", 8);
        write_u16(hdr.data() + 8, 1);
        write_u16(hdr.data() + 14, 6);
        write_sec(hdr.data(), 0x20, 0, 16384, 32768, 0);
        write_sec(hdr.data(), 0x20, 1, 32768, 16384, 0);
        write_sec(hdr.data(), 0x20, 2, 0, 0, 0);
        write_sec(hdr.data(), 0x20, 3, 0, 0, 0);
        write_sec(hdr.data(), 0x20, 4, 0, 0, 0);
        write_sec(hdr.data(), 0x20, 5, 0, 0, 0);

        inkling2::StrataHeaderInfo info{};
        std::string err;
        if (inkling2::parse_strata_header_frame(hdr.data(), hdr.size(), 65536, info, err)) {
            IK_LOG_ERROR("Test", "Overlapping 16 KiB header should have been rejected");
            return false;
        }
    }

    IK_LOG_INFO("Test", "Dual .strata header layouts (4 KiB + 16 KiB SQv2) verified");
    return true;
}

static int test_ampere_vocabulary() {
    inkling2::OsRuntime os;
    if (!os.initialize()) return 1;
    int primary = -1, count = 0;
    if (cudaGetDevice(&primary) != cudaSuccess || cudaGetDeviceCount(&count) != cudaSuccess) return 1;
    bool available = false;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) return 1;
        if (i != primary && prop.major == 8 && prop.minor == 6) available = true;
    }
    if (!available) return 77;
    constexpr int rows = 67, width = 256;
    std::vector<__nv_bfloat16> weights(rows * width);
    std::vector<float> input(width), expected(rows), actual(rows);
    for (int i = 0; i < width; ++i) input[i] = float(i % 7 - 3);
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < width; ++col) {
            const float value = float((row * 11 + col) % 13 - 6);
            weights[row * width + col] = __float2bfloat16(value);
            expected[row] += value * input[col];
        }
    }
    inkling2::AmpereHead head;
    if (!head.prepare(rows, width)) return 1;
    const size_t bytes = weights.size() * sizeof(weights[0]);
    if (!head.upload(0, weights.data(), bytes) || head.upload(bytes, weights.data(), 2)) return 1;
    rtx3080::DeviceBuffer<float> x(width), y(rows);
    rtx3080::CudaStream stream;
    x.copy_from_host(input.data(), width, stream.get());
    if (!head.project(x.data(), y.data(), stream.get())) return 1;
    y.copy_to_host(actual.data(), rows, stream.get());
    if (cudaStreamSynchronize(stream.get()) != cudaSuccess || actual != expected) return 1;
    head.reset();
    int after = -1;
    return cudaGetDevice(&after) == cudaSuccess && after == primary ? 0 : 1;
}
static int test_ampere_gemm() {
    inkling2::OsRuntime os;
    if (!os.initialize()) {
        IK_LOG_ERROR("Test", "Ampere GEMM: OsRuntime init failed");
        return 1;
    }
    int primary = -1, count = 0;
    if (cudaGetDevice(&primary) != cudaSuccess || cudaGetDeviceCount(&count) != cudaSuccess) {
        IK_LOG_ERROR("Test", "Ampere GEMM: CUDA enumeration failed");
        return 1;
    }
    int companion = -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
            IK_LOG_ERROR("Test", "Ampere GEMM: device properties failed for ordinal=", i);
            return 1;
        }
        if (i != primary && prop.major == 8 && prop.minor == 6) {
            companion = i;
            break;
        }
    }
    if (companion < 0) return 77;
    IK_LOG_INFO("Test", "Ampere GEMM: companion CUDA ordinal=", companion, " primary=", primary);

    struct DeviceScope {
        int previous;
        explicit DeviceScope(int next) {
            (void)cudaGetDevice(&previous);
            (void)cudaSetDevice(next);
        }
        ~DeviceScope() { (void)cudaSetDevice(previous); }
    } scope(companion);

    constexpr int M = 64, N = 64, K = 1024;
    std::vector<__half> hA(static_cast<size_t>(M) * K), hB(static_cast<size_t>(N) * K);
    std::vector<float> hC(static_cast<size_t>(M) * N, 0.0f),
        hRef(static_cast<size_t>(M) * N, 0.0f);
    for (size_t i = 0; i < hA.size(); ++i) {
        // 0.1 is not exactly representable in FP16, so these inputs exercise
        // the periodic FP16 -> FP32 promotion rather than exact accumulation.
        hA[i] = __float2half(static_cast<float>(static_cast<int>(i % 17) - 8) * 0.1f);
        hB[i] = __float2half(static_cast<float>(static_cast<int>(i % 13) - 6) * 0.1f);
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(__half2float(hA[static_cast<size_t>(m) * K + k])) *
                       static_cast<double>(__half2float(hB[static_cast<size_t>(k) * N + n]));
            }
            hRef[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
        }
    }

    rtx3080::CudaStream stream;
    rtx3080::DeviceBuffer<__half> dA(hA.size()), dB(hB.size());
    rtx3080::DeviceBuffer<float> dC(hC.size());
    dA.copy_from_host(hA.data(), hA.size(), stream.get());
    dB.copy_from_host(hB.data(), hB.size(), stream.get());

    if (inkling2::kernels::launch_gemm_fp16acc_promoted_sm86(
            nullptr, dB.data(), dC.data(), M, N, K, stream.get()) != cudaErrorInvalidValue) {
        IK_LOG_ERROR("Test", "Ampere GEMM: null pointer was not rejected");
        return 1;
    }
    if (inkling2::kernels::launch_gemm_fp16acc_promoted_sm86(
            dA.data(), dB.data(), dC.data(), M + 1, N, K, stream.get()) != cudaErrorInvalidValue) {
        IK_LOG_ERROR("Test", "Ampere GEMM: unsupported shape was not rejected");
        return 1;
    }
    const cudaError_t launch_status = inkling2::kernels::launch_gemm_fp16acc_promoted_sm86(
        dA.data(), dB.data(), dC.data(), M, N, K, stream.get());
    if (launch_status != cudaSuccess) {
        IK_LOG_ERROR("Test", "Ampere GEMM: launch failed: ", cudaGetErrorString(launch_status));
        return 1;
    }
    dC.copy_to_host(hC.data(), hC.size(), stream.get());
    const cudaError_t sync_status = cudaStreamSynchronize(stream.get());
    if (sync_status != cudaSuccess) {
        IK_LOG_ERROR("Test", "Ampere GEMM: sync failed: ", cudaGetErrorString(sync_status));
        return 1;
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < hC.size(); ++i) {
        max_err = std::max(max_err, std::fabs(hC[i] - hRef[i]));
        // FP16 inner accumulation rounds each partial sum; allow a relative
        // tolerance that still rejects any wrong tile or layout mapping.
        if (std::fabs(hC[i] - hRef[i]) > 0.05f * (1.0f + std::fabs(hRef[i]))) {
            IK_LOG_ERROR("Test", "Ampere GEMM: mismatch at ", i, " got=", hC[i],
                         " expected=", hRef[i]);
            return 1;
        }
    }
    IK_LOG_INFO("Test", "Ampere sm_86 FP16-acc promoted GEMM max_abs_err=", max_err);
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--ampere-head") return test_ampere_vocabulary();
    if (argc == 2 && std::string(argv[1]) == "--ampere-gemm") return test_ampere_gemm();
    if (argc == 3 && std::string_view(argv[1]) == "--sq10-directory") {
        return test_sq10_expert_directory(argv[2]) ? 0 : 1;
    }
    inkling2::OsRuntime os;
    if (!os.initialize()) {
        IK_LOG_ERROR("Test", "OsRuntime init failed");
        return 1;
    }

    int failed = 0;
    if (!test_bf16_tensor_core_accuracy() || !test_bf16_tensor_core_accuracy(69, 67, 69)) { IK_LOG_ERROR("Test", "FAIL: BF16 TC"); ++failed; }
    if (!test_bf16_decode_projection())  { IK_LOG_ERROR("Test", "FAIL: BF16 decode projection"); ++failed; }
    if (!test_compensated_bf16_projection(19, 80) || !test_compensated_bf16_projection(33, 2304)) {
        IK_LOG_ERROR("Test", "FAIL: compensated BF16 decode Tensor Core"); ++failed;
    }
    if (!test_int8_tensor_core_accuracy() || !test_int8_tensor_core_accuracy(69, 67, 73)) { IK_LOG_ERROR("Test", "FAIL: INT8 TC"); ++failed; }
    if (!test_nvfp4_tensor_core_smoke() || !test_nvfp4_tensor_core_smoke(69, 67, 144))   { IK_LOG_ERROR("Test", "FAIL: NVFP4 TC"); ++failed; }
    if (!test_so8t_octonion_tensor_core_accuracy()) { IK_LOG_ERROR("Test", "FAIL: SO(8)T Octonion TC"); ++failed; }
    if (!test_so8t_triality_triple_tc_accuracy())   { IK_LOG_ERROR("Test", "FAIL: Spin(8) Triality Triple TC"); ++failed; }
    if (!test_relative_logits())         { IK_LOG_ERROR("Test", "FAIL: relative logits"); ++failed; }
    if (!test_grouped_q8_tensor_core()) { IK_LOG_ERROR("Test", "FAIL: grouped Q8 Tensor Core"); ++failed; }
    if (!test_q8_group_rounding())       { IK_LOG_ERROR("Test", "FAIL: Q8 group rounding"); ++failed; }
    if (!test_context_boundary(false) || !test_context_boundary(true)) {
        IK_LOG_ERROR("Test", "FAIL: 131072-position global attention or sliding cache wrap"); ++failed;
    }
    if (!::test_lora_adapter_interface())  { IK_LOG_ERROR("Test", "FAIL: Dynamic LoRA adapter interface"); ++failed; }
    if (!::test_strata_header_layouts())   { IK_LOG_ERROR("Test", "FAIL: Dual .strata header layouts"); ++failed; }

    if (!test_lora_odd_dimension_and_clamp()) { IK_LOG_ERROR("Test", "FAIL: LoRA odd dimensions and clamp"); ++failed; }
    if (!::test_lora_adapter_interface()) { IK_LOG_ERROR("Test", "FAIL: Dynamic LoRA adapter interface"); ++failed; }
    if (!::test_strata_header_layouts()) { IK_LOG_ERROR("Test", "FAIL: Dual .strata header layouts"); ++failed; }

    if (failed == 0) {
        IK_LOG_INFO("Test", "All CUDA 13.5 sm_120a tests passed");
    }
    return failed;
}
