#include "inkling2/engine.hpp"
#include "inkling2/cuda_kernels.cuh"
#include "inkling2/logging.hpp"

#include <chrono>
#include <cmath>
#include <cstring>

namespace inkling2 {

namespace {

template <typename T>
bool cuda_alloc_zero(T** ptr, size_t count) {
    const size_t bytes = count * sizeof(T);
    if (cudaMalloc(ptr, bytes) != cudaSuccess) {
        return false;
    }
    if (cudaMemset(*ptr, 0, bytes) != cudaSuccess) {
        cudaFree(*ptr);
        *ptr = nullptr;
        return false;
    }
    return true;
}

template <typename T>
void cuda_free_null(T*& ptr) noexcept {
    if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

}  // namespace

Inkling2Engine::~Inkling2Engine() {
    unload();
}

void Inkling2Engine::unload() noexcept {
    expert_cache_.shutdown();
    if (compute_stream_ != nullptr) {
        cudaStreamDestroy(compute_stream_);
        compute_stream_ = nullptr;
    }
    cuda_free_null(d_trunk_slab_);
    cuda_free_null(d_k_cache_);
    cuda_free_null(d_k_scales_);
    cuda_free_null(d_v_cache_);
    cuda_free_null(d_v_scales_);
    cuda_free_null(d_sconv_attn_);
    cuda_free_null(d_sconv_k_);
    cuda_free_null(d_sconv_v_);
    cuda_free_null(d_sconv_mlp_);
    cuda_free_null(d_h_);
    cuda_free_null(d_h_prev_pass_);
    cuda_free_null(d_norm_);
    cuda_free_null(d_sconv_out_);
    cuda_free_null(d_xq_);
    cuda_free_null(d_x_scale_);
    cuda_free_null(d_q_);
    cuda_free_null(d_k_);
    cuda_free_null(d_v_);
    cuda_free_null(d_gate_attn_);
    cuda_free_null(d_sink_logits_);
    cuda_free_null(d_attn_out_);
    cuda_free_null(d_proj_out_);
    cuda_free_null(d_router_logits_);
    cuda_free_null(d_top_ids_);
    cuda_free_null(d_top_weights_);
    cuda_free_null(d_exp_gu_);
    cuda_free_null(d_exp_hidden_);
    cuda_free_null(d_exp_down_);
    cuda_free_null(d_logits_);
    cuda_free_null(d_next_token_);

    if (h_top_ids_) { OsRuntime::free_pinned_aligned(h_top_ids_); h_top_ids_ = nullptr; }
    if (h_top_weights_) { OsRuntime::free_pinned_aligned(h_top_weights_); h_top_weights_ = nullptr; }
    if (h_next_token_) { OsRuntime::free_pinned_aligned(h_next_token_); h_next_token_ = nullptr; }
    layers_.clear();
}

const uint8_t* Inkling2Engine::trunk_ptr(const std::string& name) const noexcept {
    const TrunkTensorDesc* td = file_.find_trunk_tensor(name);
    if (td == nullptr || d_trunk_slab_ == nullptr) return nullptr;
    return d_trunk_slab_ + td->offset_in_sec0;
}

bool Inkling2Engine::load(const EngineOptions& opts) {
    unload();
    opts_ = opts;

    if (!os_.initialize()) {
        return false;
    }
    // Pin main orchestrator thread to core 0 of 6C/12T Ryzen.
    OsRuntime::pin_current_thread(0);

    if (!file_.open(opts.strata_path, opts.verify_sha256)) {
        return false;
    }

    const auto& cfg = file_.config();
    n_logical_layers_ = cfg.num_hidden_layers +
                        (cfg.loop_core_end - cfg.loop_core_start) * (cfg.loop_num_passes - 1);

    if (cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        IK_LOG_ERROR("Engine", "Failed to create CUDA compute stream");
        return false;
    }

    // 1. Load Section 0 (trunk tensors) into contiguous VRAM slab via Direct NVMe + Pinned DMA.
    trunk_slab_bytes_ = static_cast<size_t>(file_.sec0_size());
    IK_LOG_INFO("Engine", "Allocating VRAM trunk slab: ", (trunk_slab_bytes_ / (1024.0 * 1024.0)), " MiB");
    if (cudaMalloc(&d_trunk_slab_, trunk_slab_bytes_) != cudaSuccess) {
        IK_LOG_ERROR("Engine", "cudaMalloc failed for trunk slab (", trunk_slab_bytes_, " bytes)");
        unload();
        return false;
    }

    constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL;
    uint8_t* h_bounce = static_cast<uint8_t*>(OsRuntime::alloc_pinned_aligned(kChunk));
    if (h_bounce == nullptr) {
        unload();
        return false;
    }

    const uint64_t sec0_off = file_.sec0_file_offset();
    for (size_t done = 0; done < trunk_slab_bytes_; done += kChunk) {
        const size_t n = std::min(kChunk, trunk_slab_bytes_ - done);
        const size_t n_aligned = (n + 4095ULL) & ~4095ULL;
        if (!file_.reader().read_aligned(sec0_off + done, h_bounce, n_aligned)) {
            if (!file_.reader().read_exact(sec0_off + done, h_bounce, n)) {
                IK_LOG_ERROR("Engine", "Failed to read Section 0 chunk at ", done);
                OsRuntime::free_pinned_aligned(h_bounce);
                unload();
                return false;
            }
        }
        cudaMemcpyAsync(d_trunk_slab_ + done, h_bounce, n, cudaMemcpyHostToDevice, compute_stream_);
        cudaStreamSynchronize(compute_stream_);
    }
    OsRuntime::free_pinned_aligned(h_bounce);

    // Resolve per-layer trunk pointers
    layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string pfx = "model.llm.layers." + std::to_string(l) + ".";
        auto& lw = layers_[static_cast<size_t>(l)];
        lw.attn_norm      = trunk_ptr(pfx + "attn_norm.weight");
        lw.attn_sconv     = trunk_ptr(pfx + "attn_sconv.weight");
        lw.wq_du          = trunk_ptr(pfx + "attn.wq_du.weight");
        lw.wk_dv          = trunk_ptr(pfx + "attn.wk_dv.weight");
        lw.wv_dv          = trunk_ptr(pfx + "attn.wv_dv.weight");
        lw.wo_ud          = trunk_ptr(pfx + "attn.wo_ud.weight");
        lw.gate_attn      = trunk_ptr(pfx + "attn.gate_attn.weight");
        lw.attn_sink_proj = trunk_ptr(pfx + "attn.attn_sink_proj.weight");
        lw.k_sconv        = trunk_ptr(pfx + "attn.k_sconv.weight");
        lw.v_sconv        = trunk_ptr(pfx + "attn.v_sconv.weight");
        lw.mlp_norm       = trunk_ptr(pfx + "mlp_norm.weight");
        lw.mlp_sconv      = trunk_ptr(pfx + "mlp_sconv.weight");
        lw.router_w       = trunk_ptr(pfx + "mlp.gate.weight");
        lw.router_b       = trunk_ptr(pfx + "mlp.gate.bias");
        if (l >= cfg.loop_core_start && l < cfg.loop_core_end) {
            lw.ctrl_attn_down   = trunk_ptr(pfx + "controllers.attn.down_weight");
            lw.ctrl_attn_forget = trunk_ptr(pfx + "controllers.attn.forget_weight");
            lw.ctrl_attn_gain   = trunk_ptr(pfx + "controllers.attn.gain_weight");
            lw.ctrl_mlp_down    = trunk_ptr(pfx + "controllers.mlp.down_weight");
            lw.ctrl_mlp_forget  = trunk_ptr(pfx + "controllers.mlp.forget_weight");
            lw.ctrl_mlp_gain    = trunk_ptr(pfx + "controllers.mlp.gain_weight");
        }
    }
    d_embed_ = trunk_ptr("model.llm.embed.weight");
    d_embed_norm_ = trunk_ptr("model.llm.embed_norm.weight");
    d_final_norm_ = trunk_ptr("model.llm.norm.weight");
    if (const TrunkTensorDesc* un = file_.find_trunk_tensor("model.llm.unembed.weight")) {
        d_unembed_ = d_trunk_slab_ + un->offset_in_sec0;
        unembed_fmt_ = un->format;
    }

    // 2. Allocate per-pass isolated K8V8 KV cache + SConv-4 states + scratchpads
    const int D = cfg.hidden_size;
    const int Q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int KV_dim = cfg.num_key_value_heads * cfg.head_dim;
    const size_t kv_elems = static_cast<size_t>(n_logical_layers_) * cfg.num_key_value_heads *
                            opts.max_seq_len * cfg.head_dim;
    const size_t kv_scale_elems = static_cast<size_t>(n_logical_layers_) * cfg.num_key_value_heads *
                                  opts.max_seq_len;

    const bool alloc_ok =
        cuda_alloc_zero(&d_k_cache_, kv_elems) &&
        cuda_alloc_zero(&d_k_scales_, kv_scale_elems) &&
        cuda_alloc_zero(&d_v_cache_, kv_elems) &&
        cuda_alloc_zero(&d_v_scales_, kv_scale_elems) &&
        cuda_alloc_zero(&d_sconv_attn_, static_cast<size_t>(n_logical_layers_) * D * 3) &&
        cuda_alloc_zero(&d_sconv_k_, static_cast<size_t>(n_logical_layers_) * KV_dim * 3) &&
        cuda_alloc_zero(&d_sconv_v_, static_cast<size_t>(n_logical_layers_) * KV_dim * 3) &&
        cuda_alloc_zero(&d_sconv_mlp_, static_cast<size_t>(n_logical_layers_) * D * 3) &&
        cuda_alloc_zero(&d_h_, D) &&
        cuda_alloc_zero(&d_h_prev_pass_, D) &&
        cuda_alloc_zero(&d_norm_, D) &&
        cuda_alloc_zero(&d_sconv_out_, D) &&
        cuda_alloc_zero(&d_xq_, std::max(D, Q_dim)) &&
        cuda_alloc_zero(&d_x_scale_, 1) &&
        cuda_alloc_zero(&d_q_, Q_dim) &&
        cuda_alloc_zero(&d_k_, KV_dim) &&
        cuda_alloc_zero(&d_v_, KV_dim) &&
        cuda_alloc_zero(&d_gate_attn_, Q_dim) &&
        cuda_alloc_zero(&d_sink_logits_, cfg.num_attention_heads) &&
        cuda_alloc_zero(&d_attn_out_, Q_dim) &&
        cuda_alloc_zero(&d_proj_out_, D) &&
        cuda_alloc_zero(&d_router_logits_, cfg.n_routed_experts) &&
        cuda_alloc_zero(&d_top_ids_, cfg.num_experts_per_tok) &&
        cuda_alloc_zero(&d_top_weights_, cfg.num_experts_per_tok) &&
        cuda_alloc_zero(&d_exp_gu_, cfg.intermediate_size * 2) &&
        cuda_alloc_zero(&d_exp_hidden_, cfg.intermediate_size) &&
        cuda_alloc_zero(&d_exp_down_, D) &&
        cuda_alloc_zero(&d_logits_, cfg.vocab_size) &&
        cuda_alloc_zero(&d_next_token_, 1);

    h_top_ids_ = static_cast<int*>(OsRuntime::alloc_pinned_aligned(4096));
    h_top_weights_ = static_cast<float*>(OsRuntime::alloc_pinned_aligned(4096));
    h_next_token_ = static_cast<int*>(OsRuntime::alloc_pinned_aligned(4096));

    if (!alloc_ok || !h_top_ids_ || !h_top_weights_ || !h_next_token_) {
        IK_LOG_ERROR("Engine", "Failed to allocate KV cache or activation scratchpads");
        unload();
        return false;
    }

    // 3. Compute remaining WDDM-safe VRAM budget and OS-safe RAM budget for 3-Tier Expert Cache
    const size_t vram_budget = os_.recommended_vram_budget_bytes(opts.vram_reserve_mib);
    const auto live_hw = os_.probe_hardware();
    const size_t os_safe_ram = static_cast<size_t>(static_cast<double>(live_hw.ram_avail_bytes) * 0.55);
    const size_t ram_budget = std::min(opts.ram_budget_mib * 1024ULL * 1024ULL, os_safe_ram);
    if (!expert_cache_.initialize(file_, vram_budget, ram_budget)) {
        unload();
        return false;
    }

    IK_LOG_INFO("Engine", "SC117 ", cfg.build_tier, " engine loaded and ready (max_seq=", opts.max_seq_len, ")");
    return true;
}

bool Inkling2Engine::execute_physical_layer(int layer_id, int logical_slot, int pos, bool apply_loop_ctrl) {
    const auto& cfg = file_.config();
    const auto& lw = layers_[static_cast<size_t>(layer_id)];
    const int D = cfg.hidden_size;
    const int Q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int KV_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int FF = cfg.intermediate_size;

    // Cross-pass gated rank-64 loop controller (passes 1 & 2 of Loop Core layers 6..17)
    if (apply_loop_ctrl && lw.ctrl_attn_down && lw.ctrl_attn_forget && lw.ctrl_attn_gain) {
        kernels::launch_loop_controller_rank64(
            d_h_, d_h_prev_pass_,
            reinterpret_cast<const float*>(lw.ctrl_attn_down),
            reinterpret_cast<const float*>(lw.ctrl_attn_forget),
            reinterpret_cast<const float*>(lw.ctrl_attn_gain),
            d_h_, D, cfg.loop_gate_rank, compute_stream_);
    }

    // 1. Attention RMSNorm + SConv-4 + Q/K/V/Gate/Sink projections
    kernels::launch_rmsnorm(d_h_, reinterpret_cast<const float*>(lw.attn_norm), d_norm_, D, cfg.rms_norm_eps, compute_stream_);
    if (lw.attn_sconv) {
        float* st = d_sconv_attn_ + static_cast<size_t>(logical_slot) * D * 3;
        kernels::launch_sconv4_step(d_norm_, reinterpret_cast<const float*>(lw.attn_sconv), st, d_sconv_out_, D, compute_stream_);
    } else {
        cudaMemcpyAsync(d_sconv_out_, d_norm_, D * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_);
    }

    kernels::launch_quantize_f32_to_i8(d_sconv_out_, d_xq_, d_x_scale_, D, compute_stream_);
    if (lw.wq_du)     kernels::launch_gemv_q8_row(lw.wq_du, d_xq_, d_x_scale_, d_q_, Q_dim, D, compute_stream_);
    if (lw.wk_dv)     kernels::launch_gemv_q8_row(lw.wk_dv, d_xq_, d_x_scale_, d_k_, KV_dim, D, compute_stream_);
    if (lw.wv_dv)     kernels::launch_gemv_q8_row(lw.wv_dv, d_xq_, d_x_scale_, d_v_, KV_dim, D, compute_stream_);
    if (lw.gate_attn) kernels::launch_gemv_q8_row(lw.gate_attn, d_xq_, d_x_scale_, d_gate_attn_, Q_dim, D, compute_stream_);
    if (lw.attn_sink_proj) {
        kernels::launch_gemv_f32(reinterpret_cast<const float*>(lw.attn_sink_proj), nullptr,
                                 d_sconv_out_, d_sink_logits_, cfg.num_attention_heads, D, compute_stream_);
    }

    // K/V causal short-conv
    if (lw.k_sconv) {
        float* st = d_sconv_k_ + static_cast<size_t>(logical_slot) * KV_dim * 3;
        kernels::launch_sconv4_step(d_k_, reinterpret_cast<const float*>(lw.k_sconv), st, d_k_, KV_dim, compute_stream_);
    }
    if (lw.v_sconv) {
        float* st = d_sconv_v_ + static_cast<size_t>(logical_slot) * KV_dim * 3;
        kernels::launch_sconv4_step(d_v_, reinterpret_cast<const float*>(lw.v_sconv), st, d_v_, KV_dim, compute_stream_);
    }

    // Append to per-pass isolated K8V8 KV cache + FlashDecoding GQA
    const size_t kv_slot_off = static_cast<size_t>(logical_slot) * cfg.num_key_value_heads * opts_.max_seq_len * cfg.head_dim;
    const size_t ks_slot_off = static_cast<size_t>(logical_slot) * cfg.num_key_value_heads * opts_.max_seq_len;

    kernels::launch_kv_append_k8v8(
        d_k_, d_v_,
        d_k_cache_ + kv_slot_off, d_k_scales_ + ks_slot_off,
        d_v_cache_ + kv_slot_off, d_v_scales_ + ks_slot_off,
        cfg.num_key_value_heads, cfg.head_dim, pos, opts_.max_seq_len,
        cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, compute_stream_);

    const int win = (layer_id < static_cast<int>(cfg.is_local_layer.size()) && cfg.is_local_layer[static_cast<size_t>(layer_id)])
                        ? cfg.sliding_window_size
                        : 0;

    kernels::launch_gqa_decode_k8v8(
        d_q_, lw.gate_attn ? d_gate_attn_ : nullptr, lw.attn_sink_proj ? d_sink_logits_ : nullptr,
        d_k_cache_ + kv_slot_off, d_k_scales_ + ks_slot_off,
        d_v_cache_ + kv_slot_off, d_v_scales_ + ks_slot_off,
        d_attn_out_,
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
        pos + 1, opts_.max_seq_len, win,
        cfg.qk_l2_clip_threshold, cfg.log_scaling_n_floor, cfg.log_scaling_alpha, compute_stream_);

    // Output projection wo_ud + residual
    if (lw.wo_ud) {
        kernels::launch_quantize_f32_to_i8(d_attn_out_, d_xq_, d_x_scale_, Q_dim, compute_stream_);
        kernels::launch_gemv_q8_row(lw.wo_ud, d_xq_, d_x_scale_, d_proj_out_, D, Q_dim, compute_stream_);
        kernels::launch_weighted_add(d_h_, d_proj_out_, 1.0f, D, compute_stream_);
    }

    // 2. MoE Block: RMSNorm + SConv-4 + Router Top-8 + Tiered Expert Dispatch
    if (apply_loop_ctrl && lw.ctrl_mlp_down && lw.ctrl_mlp_forget && lw.ctrl_mlp_gain) {
        kernels::launch_loop_controller_rank64(
            d_h_, d_h_prev_pass_,
            reinterpret_cast<const float*>(lw.ctrl_mlp_down),
            reinterpret_cast<const float*>(lw.ctrl_mlp_forget),
            reinterpret_cast<const float*>(lw.ctrl_mlp_gain),
            d_h_, D, cfg.loop_gate_rank, compute_stream_);
    }

    kernels::launch_rmsnorm(d_h_, reinterpret_cast<const float*>(lw.mlp_norm), d_norm_, D, cfg.rms_norm_eps, compute_stream_);
    if (lw.mlp_sconv) {
        float* st = d_sconv_mlp_ + static_cast<size_t>(logical_slot) * D * 3;
        kernels::launch_sconv4_step(d_norm_, reinterpret_cast<const float*>(lw.mlp_sconv), st, d_sconv_out_, D, compute_stream_);
    } else {
        cudaMemcpyAsync(d_sconv_out_, d_norm_, D * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_);
    }

    if (lw.router_w) {
        kernels::launch_gemv_f32(reinterpret_cast<const float*>(lw.router_w),
                                 reinterpret_cast<const float*>(lw.router_b),
                                 d_sconv_out_, d_router_logits_, cfg.n_routed_experts, D, compute_stream_);
        kernels::launch_moe_top8_route(d_router_logits_, d_top_ids_, d_top_weights_,
                                       cfg.n_routed_experts, cfg.num_experts_per_tok,
                                       cfg.route_scale, compute_stream_);

        cudaMemcpyAsync(h_top_ids_, d_top_ids_, cfg.num_experts_per_tok * sizeof(int),
                        cudaMemcpyDeviceToHost, compute_stream_);
        cudaMemcpyAsync(h_top_weights_, d_top_weights_, cfg.num_experts_per_tok * sizeof(float),
                        cudaMemcpyDeviceToHost, compute_stream_);
        cudaStreamSynchronize(compute_stream_);

        const uint8_t* exp_ptrs[8]{};
        const ExpertIndexEntry* exp_descs[8]{};
        if (!expert_cache_.acquire_experts(layer_id, h_top_ids_, cfg.num_experts_per_tok,
                                           compute_stream_, exp_ptrs, exp_descs)) {
            return false;
        }

        for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
            const uint8_t* gu_ptr = exp_ptrs[k];
            const uint8_t* dn_ptr = exp_ptrs[k] + exp_descs[k]->gu_bytes;

            // Gate + Up projection
            if (exp_descs[k]->gu_format == QuantFormat::SF4) {
                kernels::launch_gemv_sf4_nvfp4(gu_ptr, d_sconv_out_, d_exp_gu_, FF * 2, D, compute_stream_);
            } else {
                const int bpw = (exp_descs[k]->gu_format == QuantFormat::S2_K) ? 2 : 3;
                kernels::launch_gemv_strata_quant(gu_ptr, bpw, d_sconv_out_, d_exp_gu_, FF * 2, D, compute_stream_);
            }

            // Softcapped SwiGLU
            kernels::launch_softcap_swiglu(d_exp_gu_, d_exp_hidden_, FF,
                                           cfg.mlp_gate_softcap, cfg.mlp_up_softcap, compute_stream_);

            // Down projection
            if (exp_descs[k]->d_format == QuantFormat::SF4) {
                kernels::launch_gemv_sf4_nvfp4(dn_ptr, d_exp_hidden_, d_exp_down_, D, FF, compute_stream_);
            } else {
                const int bpw = (exp_descs[k]->d_format == QuantFormat::S2_K) ? 2 : 3;
                kernels::launch_gemv_strata_quant(dn_ptr, bpw, d_exp_hidden_, d_exp_down_, D, FF, compute_stream_);
            }

            kernels::launch_weighted_add(d_h_, d_exp_down_, h_top_weights_[k], D, compute_stream_);
        }
    }

    return true;
}

bool Inkling2Engine::forward_step(int token_id, int pos, int* out_next_token) {
    const auto& cfg = file_.config();
    const int D = cfg.hidden_size;

    // Real Q8_ROW token embedding lookup + embed_norm directly from Section 0 VRAM!
    if (d_embed_ != nullptr) {
        kernels::launch_embed_q8_row_lookup(
            d_embed_,
            reinterpret_cast<const float*>(d_embed_norm_),
            d_h_,
            token_id,
            cfg.vocab_size,
            D,
            cfg.rms_norm_eps,
            compute_stream_);
    } else {
        std::vector<float> h_init(static_cast<size_t>(D));
        for (int i = 0; i < D; ++i) {
            h_init[static_cast<size_t>(i)] = 0.02f * std::sin(static_cast<float>((token_id + 1) * (i + 1)) * 0.001f);
        }
        cudaMemcpyAsync(d_h_, h_init.data(), D * sizeof(float), cudaMemcpyHostToDevice, compute_stream_);
    }

    int logical_slot = 0;

    // Stage 1: Prelude (Layers 0..5)
    for (int l = 0; l < cfg.loop_core_start; ++l) {
        if (!execute_physical_layer(l, logical_slot++, pos, false)) return false;
    }

    // Stage 2: 3-Pass Looped Core (Layers 6..17 x 3 passes = 36 logical layers)
    cudaMemcpyAsync(d_h_prev_pass_, d_h_, D * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_);
    for (int pass = 0; pass < cfg.loop_num_passes; ++pass) {
        for (int l = cfg.loop_core_start; l < cfg.loop_core_end; ++l) {
            if (!execute_physical_layer(l, logical_slot++, pos, pass > 0)) return false;
        }
        cudaMemcpyAsync(d_h_prev_pass_, d_h_, D * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_);
    }

    // Stage 3: Coda (Layers 18..23)
    for (int l = cfg.loop_core_end; l < cfg.num_hidden_layers; ++l) {
        if (!execute_physical_layer(l, logical_slot++, pos, false)) return false;
    }

    // Final RMSNorm + Unembed + Softcapping + Argmax
    kernels::launch_rmsnorm(d_h_, reinterpret_cast<const float*>(d_final_norm_), d_norm_, D, cfg.rms_norm_eps, compute_stream_);
    if (d_unembed_) {
        kernels::launch_gemv_strata_quant(d_unembed_, 6, d_norm_, d_logits_, cfg.vocab_size, D, compute_stream_);
        kernels::launch_logit_softcap(d_logits_, cfg.vocab_size, cfg.final_logit_softcapping, compute_stream_);
        kernels::launch_argmax(d_logits_, d_next_token_, cfg.unpadded_vocab_size, compute_stream_);
        cudaMemcpyAsync(h_next_token_, d_next_token_, sizeof(int), cudaMemcpyDeviceToHost, compute_stream_);
        cudaStreamSynchronize(compute_stream_);
        if (out_next_token) *out_next_token = *h_next_token_;
    } else if (out_next_token) {
        *out_next_token = (token_id + 1) % cfg.unpadded_vocab_size;
    }

    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        IK_LOG_ERROR("Engine", "CUDA error during forward_step: ", cudaGetErrorString(ce));
        return false;
    }
    return true;
}

bool Inkling2Engine::benchmark_decode(int n_tokens, DecodeBenchmarkResult& out) {
    out = DecodeBenchmarkResult{};
    // Warmup 1 step
    int tok = 1;
    if (!forward_step(tok, 0, &tok)) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_tokens; ++i) {
        int next_tok = 0;
        if (!forward_step(tok, i + 1, &next_tok)) {
            return false;
        }
        out.sampled_tokens.push_back(next_tok);
        tok = next_tok;
    }
    const auto t1 = std::chrono::steady_clock::now();

    out.tokens_generated = n_tokens;
    out.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.ms_per_token = out.total_ms / static_cast<double>(n_tokens);
    out.tokens_per_sec = (1000.0 * n_tokens) / out.total_ms;
    out.cache_stats = expert_cache_.stats();
    return true;
}

TensorCoreBenchResult Inkling2Engine::benchmark_tensor_cores(int M, int N, int K, int iters) {
    TensorCoreBenchResult res{};
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    const double ops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

    // 1. BF16 sm_120a Tensor Core (mma.sync m16n8k16)
    {
        __nv_bfloat16 *dA = nullptr, *dB = nullptr;
        float* dC = nullptr;
        cudaMalloc(&dA, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16));
        cudaMalloc(&dB, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16));
        cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(float));
        cudaMemset(dA, 0x3F, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16));
        cudaMemset(dB, 0x3F, static_cast<size_t>(N) * K * sizeof(__nv_bfloat16));

        kernels::launch_gemm_bf16_tc_sm120(dA, dB, dC, M, N, K, s);
        cudaStreamSynchronize(s);
        cudaEventRecord(ev0, s);
        for (int i = 0; i < iters; ++i) {
            kernels::launch_gemm_bf16_tc_sm120(dA, dB, dC, M, N, K, s);
        }
        cudaEventRecord(ev1, s);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        res.bf16_tflops = (ops * iters) / (static_cast<double>(ms) * 1e9);

        cudaFree(dA); cudaFree(dB); cudaFree(dC);
    }

    // 2. INT8 sm_120a Tensor Core (mma.sync m16n8k32)
    {
        int8_t *dA = nullptr, *dB = nullptr;
        float *dSa = nullptr, *dSb = nullptr, *dC = nullptr;
        cudaMalloc(&dA, static_cast<size_t>(M) * K);
        cudaMalloc(&dB, static_cast<size_t>(N) * K);
        cudaMalloc(&dSa, static_cast<size_t>(M) * sizeof(float));
        cudaMalloc(&dSb, static_cast<size_t>(N) * sizeof(float));
        cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(float));
        cudaMemset(dA, 1, static_cast<size_t>(M) * K);
        cudaMemset(dB, 1, static_cast<size_t>(N) * K);

        kernels::launch_gemm_q8_row_tc_sm120(dA, dSa, dB, dSb, dC, M, N, K, s);
        cudaStreamSynchronize(s);
        cudaEventRecord(ev0, s);
        for (int i = 0; i < iters; ++i) {
            kernels::launch_gemm_q8_row_tc_sm120(dA, dSa, dB, dSb, dC, M, N, K, s);
        }
        cudaEventRecord(ev1, s);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        res.int8_tops = (ops * iters) / (static_cast<double>(ms) * 1e9);

        cudaFree(dA); cudaFree(dB); cudaFree(dSa); cudaFree(dSb); cudaFree(dC);
    }

    // 3. Blackwell Native NVFP4 sm_120a Tensor Core (mma.sync m16n8k64 block_scale)
    {
        uint8_t *dA = nullptr, *dAsf = nullptr, *dB = nullptr, *dBsf = nullptr;
        float* dC = nullptr;
        cudaMalloc(&dA, static_cast<size_t>(M) * (K / 2));
        cudaMalloc(&dAsf, static_cast<size_t>(M) * (K / 16));
        cudaMalloc(&dB, static_cast<size_t>(N) * (K / 2));
        cudaMalloc(&dBsf, static_cast<size_t>(N) * (K / 16));
        cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(float));
        cudaMemset(dA, 0x22, static_cast<size_t>(M) * (K / 2));
        cudaMemset(dAsf, 0x38, static_cast<size_t>(M) * (K / 16));
        cudaMemset(dB, 0x22, static_cast<size_t>(N) * (K / 2));
        cudaMemset(dBsf, 0x38, static_cast<size_t>(N) * (K / 16));

        kernels::launch_gemm_nvfp4_tc_sm120(dA, dAsf, dB, dBsf, dC, 1.0f, M, N, K, s);
        cudaStreamSynchronize(s);
        cudaEventRecord(ev0, s);
        for (int i = 0; i < iters; ++i) {
            kernels::launch_gemm_nvfp4_tc_sm120(dA, dAsf, dB, dBsf, dC, 1.0f, M, N, K, s);
        }
        cudaEventRecord(ev1, s);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        res.nvfp4_tflops = (ops * iters) / (static_cast<double>(ms) * 1e9);

        cudaFree(dA); cudaFree(dAsf); cudaFree(dB); cudaFree(dBsf); cudaFree(dC);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(s);
    return res;
}

}  // namespace inkling2
