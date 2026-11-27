#pragma once

#include "inkling2/os_runtime.hpp"
#include "inkling2/strata_format.hpp"
#include "inkling2/tiered_cache.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace inkling2 {

struct EngineOptions {
    std::string strata_path;
    int max_seq_len = 4096;
    size_t vram_reserve_mib = 1536;
    size_t ram_budget_mib = 12288;
    bool verify_sha256 = true;
};

struct DecodeBenchmarkResult {
    int tokens_generated = 0;
    double total_ms = 0.0;
    double ms_per_token = 0.0;
    double tokens_per_sec = 0.0;
    TieredCacheStats cache_stats{};
    std::vector<int> sampled_tokens;
};

struct TensorCoreBenchResult {
    double bf16_tflops = 0.0;
    double int8_tops = 0.0;
    double nvfp4_tflops = 0.0;
};

/// From-scratch CUDA 13.5 (sm_120a) Inkling-2-Mini 3-Pass Looped MoE Inference Engine.
class Inkling2Engine {
public:
    Inkling2Engine() = default;
    ~Inkling2Engine();

    Inkling2Engine(const Inkling2Engine&) = delete;
    Inkling2Engine& operator=(const Inkling2Engine&) = delete;

    bool load(const EngineOptions& opts);
    void unload() noexcept;

    /// Run a single-token 48-logical-layer (Prelude 0..5 + 3x Loop Core 6..17 + Coda 18..23) step.
    bool forward_step(int token_id, int pos, int* out_next_token);

    /// Run an end-to-end multi-token decode benchmark on the loaded SC117 .strata model.
    bool benchmark_decode(int n_tokens, DecodeBenchmarkResult& out);

    /// Run Blackwell sm_120a CUDA 13.5 Tensor Core microbenchmarks (BF16 / INT8 / NVFP4).
    static TensorCoreBenchResult benchmark_tensor_cores(int M = 1024, int N = 2304, int K = 2304, int iters = 50);

    const StrataFile& file() const noexcept { return file_; }

private:
    struct LayerWeights {
        const uint8_t* attn_norm = nullptr;
        const uint8_t* attn_sconv = nullptr;
        const uint8_t* wq_du = nullptr;
        const uint8_t* wk_dv = nullptr;
        const uint8_t* wv_dv = nullptr;
        const uint8_t* wo_ud = nullptr;
        const uint8_t* gate_attn = nullptr;
        const uint8_t* attn_sink_proj = nullptr;
        const uint8_t* k_sconv = nullptr;
        const uint8_t* v_sconv = nullptr;
        const uint8_t* mlp_norm = nullptr;
        const uint8_t* mlp_sconv = nullptr;
        const uint8_t* router_w = nullptr;
        const uint8_t* router_b = nullptr;
        // Loop Core rank-64 cross-pass controllers (layers 6..17)
        const uint8_t* ctrl_attn_down = nullptr;
        const uint8_t* ctrl_attn_forget = nullptr;
        const uint8_t* ctrl_attn_gain = nullptr;
        const uint8_t* ctrl_mlp_down = nullptr;
        const uint8_t* ctrl_mlp_forget = nullptr;
        const uint8_t* ctrl_mlp_gain = nullptr;
    };

    const uint8_t* trunk_ptr(const std::string& name) const noexcept;
    bool execute_physical_layer(int layer_id, int logical_slot, int pos, bool apply_loop_ctrl);

    OsRuntime os_;
    StrataFile file_;
    TieredExpertCache expert_cache_;
    EngineOptions opts_{};

    // Contiguous VRAM slab holding Section 0 (trunk tensors)
    uint8_t* d_trunk_slab_ = nullptr;
    size_t trunk_slab_bytes_ = 0;

    std::vector<LayerWeights> layers_;
    const uint8_t* d_embed_ = nullptr;
    const uint8_t* d_embed_norm_ = nullptr;
    const uint8_t* d_final_norm_ = nullptr;
    const uint8_t* d_unembed_ = nullptr;
    QuantFormat unembed_fmt_ = QuantFormat::S6_K;

    // K8V8 KV Cache: 48 logical layer slots (isolated per loop pass!)
    int n_logical_layers_ = 48;
    int8_t* d_k_cache_ = nullptr;
    float* d_k_scales_ = nullptr;
    int8_t* d_v_cache_ = nullptr;
    float* d_v_scales_ = nullptr;

    // Causal SConv-4 states (per logical slot)
    float* d_sconv_attn_ = nullptr;
    float* d_sconv_k_ = nullptr;
    float* d_sconv_v_ = nullptr;
    float* d_sconv_mlp_ = nullptr;

    // Activation scratchpads
    float* d_h_ = nullptr;
    float* d_h_prev_pass_ = nullptr;
    float* d_norm_ = nullptr;
    float* d_sconv_out_ = nullptr;
    int8_t* d_xq_ = nullptr;
    float* d_x_scale_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_gate_attn_ = nullptr;
    float* d_sink_logits_ = nullptr;
    float* d_attn_out_ = nullptr;
    float* d_proj_out_ = nullptr;
    float* d_router_logits_ = nullptr;
    int* d_top_ids_ = nullptr;
    float* d_top_weights_ = nullptr;
    float* d_exp_gu_ = nullptr;
    float* d_exp_hidden_ = nullptr;
    float* d_exp_down_ = nullptr;
    float* d_logits_ = nullptr;
    int* d_next_token_ = nullptr;

    // Pinned host staging for Top-8 router IDs & weights
    int* h_top_ids_ = nullptr;
    float* h_top_weights_ = nullptr;
    int* h_next_token_ = nullptr;

    cudaStream_t compute_stream_ = nullptr;
};

}  // namespace inkling2
