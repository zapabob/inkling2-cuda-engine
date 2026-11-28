#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace inkling2 {

/// Read-only status snapshot of the Dynamic LoRA adapter interface (Neon Phase 6.1).
struct AdapterStatus {
    bool loaded = false;
    bool active = false;
    bool device_ready = false;
    bool has_rollback_snapshot = false;
    uint32_t hidden_dim = 0;
    uint32_t rank = 0;
    float alpha = 0.0f;
    uint64_t evolution_steps = 0;
    std::string source_path;
};

/// Explicit Dynamic LoRA Adapter Manager for SC117 CUDA Engine (Phase 6.1).
///
/// Base model weights W0 remain strictly read-only. When active, uploads `(A, B)` to
/// dedicated VRAM buffers and applies on GPU:
///   h_effective = h_base + clamp((alpha / rank) * B @ (A @ h_base), max_delta_norm)
/// When inactive, forward outputs are bit-identical to the unmodified base engine.
class LoraAdapterManager {
public:
    LoraAdapterManager() = default;
    ~LoraAdapterManager();

    LoraAdapterManager(const LoraAdapterManager&) = delete;
    LoraAdapterManager& operator=(const LoraAdapterManager&) = delete;

    /// Load an `.iklora` (`IKLORA1\0`) adapter file into the staged slot without modifying W0.
    bool load_adapter(const std::string& path, std::string& error_out);

    /// Load an in-memory adapter directly (for unit tests and programmatic validation).
    bool load_adapter_memory(
        uint32_t hidden_dim,
        uint32_t rank,
        float alpha,
        uint64_t evolution_steps,
        std::vector<float> matrix_a,
        std::vector<float> matrix_b,
        std::string& error_out);

    /// Validate staged adapter dimensions, finiteness, and bounds against expected hidden_dim.
    bool validate_adapter(uint32_t expected_hidden_dim, std::string& error_out) const;

    /// Activate the validated adapter and upload `(A, B)` to GPU VRAM (saving previous snapshot).
    bool activate_adapter(uint32_t expected_hidden_dim, std::string& error_out);

    /// Deactivate the active adapter immediately (restoring exact unmodified W0 inference).
    void deactivate_adapter();

    /// Roll back to the previous active adapter snapshot and re-upload to GPU VRAM.
    bool rollback_adapter(std::string& error_out);

    /// Fast inline check used in the SC117 forward loop.
    bool is_active() const noexcept { return active_.has_value() && d_a_ && d_b_ && d_z_ && d_delta_ && d_norm_sq_; }

    /// Return structured adapter telemetry.
    AdapterStatus adapter_status() const;

    /// Host-side reference residual application (used for CPU/GPU cross-validation).
    void apply_residual(const float* input_x, float* output_y, uint32_t dim, float max_delta_norm = 2.0f) const;

    /// GPU device-side residual injection directly inside SC117 forward_step on `stream`.
    void apply_residual_device(float* d_h, uint32_t dim, cudaStream_t stream, float max_delta_norm = 2.0f) const;

private:
    struct AdapterWeights {
        uint32_t hidden_dim = 0;
        uint32_t rank = 0;
        float alpha = 0.0f;
        uint64_t evolution_steps = 0;
        std::vector<float> a; // [rank, hidden_dim]
        std::vector<float> b; // [hidden_dim, rank]
        std::string source_path;
    };

    static bool validate_weights(const AdapterWeights& w, uint32_t expected_hidden_dim, std::string& error_out);
    bool upload_active_to_device(std::string& error_out);
    void free_device_buffers() noexcept;
    void swap_active(LoraAdapterManager& candidate) noexcept;

    std::optional<AdapterWeights> staged_;
    std::optional<AdapterWeights> active_;
    std::optional<AdapterWeights> previous_active_;

    float* d_a_ = nullptr;
    float* d_b_ = nullptr;
    float* d_z_ = nullptr;
    float* d_delta_ = nullptr;
    float* d_norm_sq_ = nullptr;
    size_t d_elems_ = 0;
    uint32_t d_dim_ = 0;
    uint32_t d_rank_ = 0;
};

} // namespace inkling2
