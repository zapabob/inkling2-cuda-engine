#include "inkling2/lora_adapter.hpp"
#include "inkling2/cuda_kernels.cuh"
#include "inkling2/logging.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <utility>

namespace inkling2 {

namespace {
constexpr char kLoraMagic[8] = {'I', 'K', 'L', 'O', 'R', 'A', '1', '\0'};
constexpr uint32_t kMaxRank = 128;
constexpr uint32_t kMaxHiddenDim = 16384;

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
        | (static_cast<uint32_t>(p[1]) << 8)
        | (static_cast<uint32_t>(p[2]) << 16)
        | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

float read_f32_le(const uint8_t* p) {
    uint32_t bits = read_u32_le(p);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}
} // namespace

LoraAdapterManager::~LoraAdapterManager() {
    free_device_buffers();
}

void LoraAdapterManager::free_device_buffers() noexcept {
    if (d_a_) { cudaFree(d_a_); d_a_ = nullptr; }
    if (d_b_) { cudaFree(d_b_); d_b_ = nullptr; }
    if (d_z_) { cudaFree(d_z_); d_z_ = nullptr; }
    if (d_delta_) { cudaFree(d_delta_); d_delta_ = nullptr; }
    if (d_norm_sq_) { cudaFree(d_norm_sq_); d_norm_sq_ = nullptr; }
    d_elems_ = 0;
    d_dim_ = 0;
    d_rank_ = 0;
}

bool LoraAdapterManager::upload_active_to_device(std::string& error_out) {
    if (!active_.has_value()) {
        free_device_buffers();
        return true;
    }
    const AdapterWeights& w = *active_;
    const size_t elems = static_cast<size_t>(w.hidden_dim) * static_cast<size_t>(w.rank);
    if (elems != d_elems_ || w.hidden_dim != d_dim_ || w.rank != d_rank_ || !d_a_ || !d_b_) {
        free_device_buffers();
        if (cudaMalloc(&d_a_, elems * sizeof(float)) != cudaSuccess
            || cudaMalloc(&d_b_, elems * sizeof(float)) != cudaSuccess
            || cudaMalloc(&d_z_, w.rank * sizeof(float)) != cudaSuccess
            || cudaMalloc(&d_delta_, w.hidden_dim * sizeof(float)) != cudaSuccess
            || cudaMalloc(&d_norm_sq_, sizeof(float)) != cudaSuccess) {
            free_device_buffers();
            error_out = "cudaMalloc failed for Dynamic LoRA device buffers";
            return false;
        }
        d_elems_ = elems;
        d_dim_ = w.hidden_dim;
        d_rank_ = w.rank;
    }
    if (cudaMemcpy(d_a_, w.a.data(), elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(d_b_, w.b.data(), elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        free_device_buffers();
        error_out = "cudaMemcpy failed uploading Dynamic LoRA matrices";
        return false;
    }
    return true;
}

bool LoraAdapterManager::validate_weights(
    const AdapterWeights& w,
    uint32_t expected_hidden_dim,
    std::string& error_out) {
    if (w.hidden_dim == 0 || w.hidden_dim > kMaxHiddenDim) {
        error_out = "adapter hidden_dim out of valid range";
        return false;
    }
    if (expected_hidden_dim != 0 && w.hidden_dim != expected_hidden_dim) {
        error_out = "adapter hidden_dim does not match SC117 tensor dimension";
        return false;
    }
    if (w.rank == 0 || w.rank > kMaxRank) {
        error_out = "adapter rank out of valid range";
        return false;
    }
    if (!std::isfinite(w.alpha) || w.alpha < 0.0f) {
        error_out = "adapter alpha is non-finite or negative";
        return false;
    }
    const size_t expected_elems = static_cast<size_t>(w.hidden_dim) * static_cast<size_t>(w.rank);
    if (w.a.size() != expected_elems || w.b.size() != expected_elems) {
        error_out = "adapter matrix element count mismatch";
        return false;
    }
    for (float v : w.a) {
        if (!std::isfinite(v)) {
            error_out = "adapter matrix A contains non-finite value";
            return false;
        }
    }
    for (float v : w.b) {
        if (!std::isfinite(v)) {
            error_out = "adapter matrix B contains non-finite value";
            return false;
        }
    }
    return true;
}

bool LoraAdapterManager::load_adapter(const std::string& path, std::string& error_out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        error_out = "failed to open adapter file: " + path;
        return false;
    }
    const std::streamsize file_size = ifs.tellg();
    if (file_size < 28) {
        error_out = "adapter file truncated (<28 bytes)";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    uint8_t hdr[28]{};
    if (!ifs.read(reinterpret_cast<char*>(hdr), 28)) {
        error_out = "failed reading adapter header";
        return false;
    }
    if (std::memcmp(hdr, kLoraMagic, 8) != 0) {
        error_out = "invalid IKLORA1 magic";
        return false;
    }
    const uint32_t hidden_dim = read_u32_le(hdr + 8);
    const uint32_t rank = read_u32_le(hdr + 12);
    const float alpha = read_f32_le(hdr + 16);
    const uint64_t steps = read_u64_le(hdr + 20);
    if (hidden_dim == 0 || hidden_dim > kMaxHiddenDim || rank == 0 || rank > kMaxRank) {
        error_out = "adapter header dimensions exceed allowed bounds";
        return false;
    }

    const size_t elems = static_cast<size_t>(hidden_dim) * static_cast<size_t>(rank);
    const size_t expected_bytes = 28 + elems * 2 * sizeof(float);
    if (static_cast<size_t>(file_size) != expected_bytes) {
        error_out = "adapter file size does not match header dimensions";
        return false;
    }

    std::vector<uint8_t> raw(elems * 2 * sizeof(float));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()))) {
        error_out = "failed reading adapter tensor payload";
        return false;
    }

    AdapterWeights w;
    w.hidden_dim = hidden_dim;
    w.rank = rank;
    w.alpha = alpha;
    w.evolution_steps = steps;
    w.source_path = path;
    w.a.resize(elems);
    w.b.resize(elems);
    for (size_t i = 0; i < elems; ++i) {
        w.a[i] = read_f32_le(raw.data() + i * 4);
        w.b[i] = read_f32_le(raw.data() + (elems + i) * 4);
    }
    if (!validate_weights(w, 0, error_out)) {
        return false;
    }
    staged_ = std::move(w);
    return true;
}

bool LoraAdapterManager::load_adapter_memory(
    uint32_t hidden_dim,
    uint32_t rank,
    float alpha,
    uint64_t evolution_steps,
    std::vector<float> matrix_a,
    std::vector<float> matrix_b,
    std::string& error_out) {
    AdapterWeights w;
    w.hidden_dim = hidden_dim;
    w.rank = rank;
    w.alpha = alpha;
    w.evolution_steps = evolution_steps;
    w.a = std::move(matrix_a);
    w.b = std::move(matrix_b);
    w.source_path = "<memory>";
    if (!validate_weights(w, 0, error_out)) {
        return false;
    }
    staged_ = std::move(w);
    return true;
}

bool LoraAdapterManager::validate_adapter(uint32_t expected_hidden_dim, std::string& error_out) const {
    if (!staged_.has_value()) {
        error_out = "no adapter is staged";
        return false;
    }
    return validate_weights(*staged_, expected_hidden_dim, error_out);
}

void LoraAdapterManager::swap_active(LoraAdapterManager& candidate) noexcept {
    active_.swap(candidate.active_);
    std::swap(d_a_, candidate.d_a_);
    std::swap(d_b_, candidate.d_b_);
    std::swap(d_z_, candidate.d_z_);
    std::swap(d_delta_, candidate.d_delta_);
    std::swap(d_norm_sq_, candidate.d_norm_sq_);
    std::swap(d_elems_, candidate.d_elems_);
    std::swap(d_dim_, candidate.d_dim_);
    std::swap(d_rank_, candidate.d_rank_);
}

bool LoraAdapterManager::activate_adapter(uint32_t expected_hidden_dim, std::string& error_out) {
    if (expected_hidden_dim == 0) {
        error_out = "load the base model before activating an adapter";
        return false;
    }
    if (!validate_adapter(expected_hidden_dim, error_out)) {
        return false;
    }
    // Candidate ownership keeps every old buffer and snapshot intact on failure.
    LoraAdapterManager candidate;
    candidate.active_ = staged_;
    if (!candidate.upload_active_to_device(error_out)) {
        return false;
    }
    swap_active(candidate);
    previous_active_ = std::move(candidate.active_);
    return true;
}

void LoraAdapterManager::deactivate_adapter() {
    if (active_.has_value()) {
        previous_active_ = std::move(active_);
        active_.reset();
    }
    free_device_buffers();
}

bool LoraAdapterManager::rollback_adapter(std::string& error_out) {
    if (!previous_active_.has_value()) {
        error_out = "no previous adapter snapshot available for rollback";
        return false;
    }
    LoraAdapterManager candidate;
    candidate.active_ = previous_active_;
    if (!candidate.upload_active_to_device(error_out)) {
        return false;
    }
    swap_active(candidate);
    previous_active_ = std::move(candidate.active_);
    return true;
}

AdapterStatus LoraAdapterManager::adapter_status() const {
    AdapterStatus st;
    st.loaded = staged_.has_value() || active_.has_value();
    st.active = active_.has_value();
    st.device_ready = is_active();
    st.has_rollback_snapshot = previous_active_.has_value();
    const auto& ref = active_.has_value() ? active_ : staged_;
    if (ref.has_value()) {
        st.hidden_dim = ref->hidden_dim;
        st.rank = ref->rank;
        st.alpha = ref->alpha;
        st.evolution_steps = ref->evolution_steps;
        st.source_path = ref->source_path;
    }
    return st;
}

void LoraAdapterManager::apply_residual(
    const float* input_x,
    float* output_y,
    uint32_t dim,
    float max_delta_norm) const {
    if (!is_active() || input_x == nullptr || output_y == nullptr
        || !std::isfinite(max_delta_norm) || max_delta_norm <= 0.0f) {
        return;
    }
    const AdapterWeights& w = *active_;
    if (w.hidden_dim != dim) {
        return;
    }
    const uint32_t r = w.rank;
    std::vector<float> z(r, 0.0f);
    for (uint32_t ri = 0; ri < r; ++ri) {
        float acc = 0.0f;
        const float* row = w.a.data() + static_cast<size_t>(ri) * dim;
        for (uint32_t j = 0; j < dim; ++j) {
            acc += row[j] * input_x[j];
        }
        z[ri] = acc;
    }

    const float scale = w.alpha / static_cast<float>(r);
    std::vector<float> delta(dim, 0.0f);
    double sq_norm = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        float acc = 0.0f;
        const float* row = w.b.data() + static_cast<size_t>(i) * r;
        for (uint32_t ri = 0; ri < r; ++ri) {
            acc += row[ri] * z[ri];
        }
        const float val = acc * scale;
        if (!std::isfinite(val)) return;
        delta[i] = val;
        sq_norm += static_cast<double>(val) * val;
    }

    const double norm = std::sqrt(sq_norm);
    const float clamp_factor =
        norm > max_delta_norm ? static_cast<float>(max_delta_norm / norm) : 1.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        output_y[i] += delta[i] * clamp_factor;
    }
}

void LoraAdapterManager::apply_residual_device(
    float* d_h,
    uint32_t dim,
    cudaStream_t stream,
    float max_delta_norm) const {
    if (!is_active() || d_h == nullptr
        || !std::isfinite(max_delta_norm) || max_delta_norm <= 0.0f) {
        return;
    }
    const AdapterWeights& w = *active_;
    if (w.hidden_dim != dim) {
        return;
    }
    kernels::launch_lora_residual_f32(
        d_a_,
        d_b_,
        d_h,
        d_z_,
        d_delta_,
        d_norm_sq_,
        static_cast<int>(dim),
        static_cast<int>(w.rank),
        w.alpha,
        max_delta_norm,
        stream);
}

} // namespace inkling2
