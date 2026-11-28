#include "inkling2/ampere_head.hpp"
#include "inkling2/logging.hpp"
#include "../third_party/rtx3080/cuda_runtime_utils.hpp"
#include "../third_party/rtx3080/warp_sum.cuh"
#include <cuda_bf16.h>
#include <cstdlib>
#include <string_view>

namespace inkling2 {
namespace {
// Each vocabulary row keeps the primary GEMV's lane assignment, FMA and reduction order.
__global__ void vocabulary_bf16(const __nv_bfloat16* weights, const float* input,
                                float* output, int rows, int width) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    float sum = 0;
    for (int i = lane; i < width; i += 32)
        sum = fmaf(__bfloat162float(weights[static_cast<size_t>(row) * width + i]), input[i], sum);
    sum = rtx3080::detail::warp_reduce_sum(sum);
    if (!lane) output[row] = sum;
}

struct DeviceScope {
    int previous;
    explicit DeviceScope(int next) {
        RTX3080_CUDA_CHECK(cudaGetDevice(&previous));
        RTX3080_CUDA_CHECK(cudaSetDevice(next));
    }
    ~DeviceScope() { (void)cudaSetDevice(previous); }
};
struct HostBuffer {
    float* data = nullptr;
    explicit HostBuffer(int size) {
        RTX3080_CUDA_CHECK(cudaHostAlloc(&data, sizeof(float) * size, cudaHostAllocPortable));
    }
    ~HostBuffer() { (void)cudaFreeHost(data); }
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
};
}
struct AmpereHead::State {
    int device, rows, width;
    rtx3080::CudaStream stream;
    rtx3080::DeviceBuffer<__nv_bfloat16> weights;
    rtx3080::DeviceBuffer<float> input, logits;
    HostBuffer host_input, host_logits;
    State(int ordinal, int n, int k) : device(ordinal), rows(n), width(k),
        weights(static_cast<size_t>(n) * k), input(k), logits(n), host_input(k), host_logits(n) {}
};

AmpereHead::AmpereHead() = default;
AmpereHead::~AmpereHead() { reset(); }
void AmpereHead::reset() noexcept {
    if (!state_) return;
    int previous = -1;
    (void)cudaGetDevice(&previous);
    (void)cudaSetDevice(state_->device);
    state_.reset();
    if (previous >= 0) (void)cudaSetDevice(previous);
}

bool AmpereHead::prepare(int rows, int width) {
    reset();
    const char* setting = std::getenv("INKLING2_AMPERE_HEAD");
    if (setting && std::string_view(setting) == "0") return false;
    int count = 0, primary = -1;
    if (cudaGetDevice(&primary) != cudaSuccess || cudaGetDeviceCount(&count) != cudaSuccess) return false;
    for (int ordinal = 0; ordinal < count; ++ordinal) {
        cudaDeviceProp prop{};
        if (ordinal == primary || cudaGetDeviceProperties(&prop, ordinal) != cudaSuccess ||
            prop.major != 8 || prop.minor != 6) continue;
        try {
            DeviceScope selected(ordinal);
            size_t available = 0, total = 0;
            RTX3080_CUDA_CHECK(cudaMemGetInfo(&available, &total));
            const size_t bytes = static_cast<size_t>(rows) * width * sizeof(__nv_bfloat16);
            if (available < bytes + size_t{512} * 1024 * 1024) continue;
            state_ = std::make_unique<State>(ordinal, rows, width);
            IK_LOG_INFO("AmpereHead", prop.name, " CUDA ordinal=", ordinal,
                        " BF16 vocabulary projection bytes=", bytes);
            return true;
        } catch (const std::exception& e) {
            (void)cudaGetLastError();
            IK_LOG_WARN("AmpereHead", "Companion unavailable: ", e.what());
        }
    }
    return false;
}

bool AmpereHead::upload(size_t offset, const void* source, size_t bytes) {
    auto& s = *state_;
    try {
        DeviceScope selected(s.device);
        if (offset > s.weights.size() * 2 || bytes > s.weights.size() * 2 - offset) return false;
        auto* dst = reinterpret_cast<char*>(s.weights.data()) + offset;
        RTX3080_CUDA_CHECK(cudaMemcpyAsync(dst, source, bytes, cudaMemcpyHostToDevice, s.stream.get()));
        RTX3080_CUDA_CHECK(cudaStreamSynchronize(s.stream.get()));
        return true;
    } catch (const std::exception& e) { IK_LOG_ERROR("AmpereHead", e.what()); return false; }
}

bool AmpereHead::project(const float* primary_input, float* primary_logits, cudaStream_t primary_stream) {
    auto& s = *state_;
    try {
        RTX3080_CUDA_CHECK(cudaMemcpyAsync(s.host_input.data, primary_input, sizeof(float) * s.width,
                                          cudaMemcpyDeviceToHost, primary_stream));
        RTX3080_CUDA_CHECK(cudaStreamSynchronize(primary_stream));
        {
            DeviceScope selected(s.device);
            s.input.copy_from_host(s.host_input.data, s.width, s.stream.get());
            vocabulary_bf16<<<(s.rows + 7) / 8, 256, 0, s.stream.get()>>>(
                s.weights.data(), s.input.data(), s.logits.data(), s.rows, s.width);
            RTX3080_CUDA_CHECK(cudaGetLastError());
            s.logits.copy_to_host(s.host_logits.data, s.rows, s.stream.get());
            RTX3080_CUDA_CHECK(cudaStreamSynchronize(s.stream.get()));
        }
        RTX3080_CUDA_CHECK(cudaMemcpyAsync(primary_logits, s.host_logits.data, sizeof(float) * s.rows,
                                          cudaMemcpyHostToDevice, primary_stream));
        return true;
    } catch (const std::exception& e) { IK_LOG_ERROR("AmpereHead", e.what()); return false; }
}
}
