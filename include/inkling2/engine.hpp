#pragma once

#include "inkling2/ampere_head.hpp"
#include "inkling2/lora_adapter.hpp"
#include "inkling2/os_runtime.hpp"
#include "inkling2/strata_format.hpp"
#include "inkling2/tiered_cache.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace inkling2 {

struct EngineOptions {
    static constexpr int max_supported_context = 131072;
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
    bool reset_sequence();
    /// Process a validated prompt. A resident CHiPS worker may restore its last matching prefix.
    bool prefill(const std::vector<int>& tokens, int max_new, bool reuse, int& next, size_t& reused);
    void forget_prompt() noexcept { prefix_tokens_.clear(); }
    TieredCacheStats expert_stats() const noexcept { return expert_cache_.stats(); }
    struct ProjectionStats {
        uint64_t graph_builds{}, graph_launches{}, q8_mma_launches{}, bf16_mma_launches{};
    };
    ProjectionStats projection_stats() const noexcept { return projection_stats_; }

    /// Run a single-token 48-logical-layer (Prelude 0..5 + 3x Loop Core 6..17 + Coda 18..23) step.
    bool forward_step(int token_id, int pos, int* out_next_token);

    /// Choose from the last step's logits while emitting a declared channel header.
    bool select_allowed_token(const std::vector<int>& allowed, int& next) const;

    /// Run an end-to-end multi-token decode benchmark on the loaded SC117 .strata model.
    bool benchmark_decode(int n_tokens, DecodeBenchmarkResult& out, const std::vector<int>& replay = {});

    /// Run Blackwell sm_120a CUDA 13.5 Tensor Core microbenchmarks (BF16 / INT8 / NVFP4).
    static TensorCoreBenchResult benchmark_tensor_cores(int M = 1024, int N = 2304, int K = 2304, int iters = 50);

    const StrataFile& file() const noexcept { return file_; }
    LoraAdapterManager& lora_adapter() noexcept { return lora_adapter_; }
    const LoraAdapterManager& lora_adapter() const noexcept { return lora_adapter_; }

private:
    struct Controller {
        const float* down = nullptr;
        const float* forget = nullptr;
        const float* gain = nullptr;
    };
    struct AttentionProjection {
        const uint8_t* data = nullptr;
        QuantFormat format = QuantFormat::Q8_ROW;

        explicit operator bool() const noexcept { return data != nullptr; }
    };
    struct LayerWeights {
        std::array<const float*, 3> input_norm{};
        const float* attn_queries = nullptr;
        const float* mlp_query = nullptr;
        const uint8_t* attn_sconv = nullptr;
        AttentionProjection wq_du;
        AttentionProjection wr_du;
        const float* q_scale = nullptr;
        const float* r_scale = nullptr;
        const float* rel_proj = nullptr;
        bool q_scale_shared = false;
        bool r_scale_shared = false;
        AttentionProjection wk_dv;
        AttentionProjection wv_dv;
        AttentionProjection wo_ud;
        AttentionProjection gate_attn;
        const uint8_t* attn_sink_proj = nullptr;
        const uint8_t* k_sconv = nullptr;
        const uint8_t* v_sconv = nullptr;
        const float* k_dynamic = nullptr;
        const float* v_dynamic = nullptr;
        const uint8_t* mlp_norm = nullptr;
        const uint8_t* mlp_sconv = nullptr;
        const uint8_t* router_w = nullptr;
        const uint8_t* router_b = nullptr;
        std::array<Controller, 4> controllers{};
    };

    const uint8_t* trunk_ptr(const std::string& name) const noexcept;
    bool execute_physical_layer(int layer_id, int logical_slot, int pos, int& depth_count, int prior_depth_count);

    bool advance_hidden(int token_id, int pos, int& depth_count);
    bool project_output(int depth_count, int* out_next_token);
    bool copy_prefix_convolutions(bool restore);
    std::vector<int> prefix_tokens_;
    float* d_prefix_conv_ = nullptr;

    OsRuntime os_;
    StrataFile file_;
    AmpereHead ampere_head_;
    size_t head_offset_ = 0;
    size_t head_bytes_ = 0;
    TieredExpertCache expert_cache_;
    LoraAdapterManager lora_adapter_;
    EngineOptions opts_{};
    // Prefix offsets in positions, one entry per logical visit plus an end sentinel.
    std::vector<size_t> kv_offsets_;

    // Contiguous VRAM slab holding Section 0 (trunk tensors)
    uint8_t* d_trunk_slab_ = nullptr;
    size_t trunk_slab_bytes_ = 0;

    std::vector<LayerWeights> layers_;
    struct ProjectionGraph {
        cudaGraphExec_t executable{};
        uint64_t q8_nodes{};
        uint64_t bf16_nodes{};
    };
    std::vector<ProjectionGraph> projection_graphs_;
    ProjectionStats projection_stats_{};
    bool use_q8_tensor_cores_ = false;
    bool use_bf16_tensor_cores_ = false;
    int8_t* d_q8_codes_ = nullptr;
    float* d_q8_scales_ = nullptr;
    const uint8_t* d_embed_ = nullptr;
    const uint8_t* d_embed_norm_ = nullptr;
    const uint8_t* d_final_norm_ = nullptr;
    const float* d_final_query_ = nullptr;
    const float* d_cross_queries_ = nullptr;
    const float* d_cross_kv_queries_ = nullptr;
    const uint8_t* d_unembed_ = nullptr;
    QuantFormat embed_fmt_ = QuantFormat::Q8_ROW;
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
    float* d_depth_ = nullptr;
    float* d_prior_depth_ = nullptr;
    float* d_prelude_ = nullptr;
    float* d_messages_ = nullptr;
    float* d_sub_input_ = nullptr;
    float* d_dynamic_taps_ = nullptr;
    float* d_norm_ = nullptr;
    float* d_quantized_input_ = nullptr;
    float* d_sconv_out_ = nullptr;
    float* d_q_ = nullptr;
    float* d_r_ = nullptr;
    float* d_rel_logits_ = nullptr;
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
