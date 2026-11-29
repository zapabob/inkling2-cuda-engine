#include "inkling2/engine.hpp"
#include "inkling2/cuda_kernels.cuh"
#include "inkling2/logging.hpp"

#include <algorithm>
#include <chrono>
#include <charconv>
#include <cstdlib>
#include <string_view>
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

bool cap_expert_budget(const char* variable, size_t& bytes) {
    const char* value = std::getenv(variable);
    if (!value) return true;
    const std::string_view text(value);
    unsigned int mib = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, mib);
    if (result.ec != std::errc{} || result.ptr != end || mib > 1048576) {
        IK_LOG_ERROR("Engine", "Expected a non-negative MiB limit in ", variable);
        return false;
    }
    bytes = std::min(bytes, size_t{1024 * 1024} * mib);
    return true;
}

int expert_bits(QuantFormat format) noexcept {
    switch (format) {
    case QuantFormat::S2_K: return 2;
    case QuantFormat::S3_K: return 3;
    case QuantFormat::S4_K: return 4;
    case QuantFormat::S5_K: return 5;
    default: return 0;
    }
}

size_t expert_matrix_bytes(QuantFormat format, size_t rows, size_t width, bool gate_up) {
    const size_t elements = rows * width;
    if (format == QuantFormat::MX8) return elements + elements / 32;
    if (format == QuantFormat::SF4) return elements / 2 + elements / 16 + (gate_up ? 16 : 0);
    const int bits = expert_bits(format);
    if (bits == 0) return 0;
    return (gate_up ? rows / 2 * sizeof(__half) : 0) + elements / 256 * (6 + 32 * bits);
}

}  // namespace

Inkling2Engine::~Inkling2Engine() {
    unload();
}

void Inkling2Engine::unload() noexcept {
    if (compute_stream_) cudaStreamSynchronize(compute_stream_);
    for (const auto& graph : projection_graphs_)
        if (graph.executable) cudaGraphExecDestroy(graph.executable);
    projection_graphs_.clear();
    projection_stats_ = {};
    ampere_head_.reset();
    head_bytes_ = head_offset_ = 0;
    cuda_free_null(d_q8_codes_);
    cuda_free_null(d_q8_scales_);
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
    forget_prompt();
    cuda_free_null(d_prefix_conv_);
    cuda_free_null(d_sconv_attn_);
    cuda_free_null(d_sconv_k_);
    cuda_free_null(d_sconv_v_);
    cuda_free_null(d_sconv_mlp_);
    cuda_free_null(d_h_);
    cuda_free_null(d_h_prev_pass_);
    cuda_free_null(d_depth_);
    cuda_free_null(d_prior_depth_);
    cuda_free_null(d_prelude_);
    cuda_free_null(d_messages_);
    cuda_free_null(d_sub_input_);
    cuda_free_null(d_dynamic_taps_);
    cuda_free_null(d_norm_);
    cuda_free_null(d_quantized_input_);
    cuda_free_null(d_sconv_out_);
    cuda_free_null(d_q_);
    cuda_free_null(d_r_);
    cuda_free_null(d_rel_logits_);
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
    kv_offsets_.clear();
}

const uint8_t* Inkling2Engine::trunk_ptr(const std::string& name) const noexcept {
    const TrunkTensorDesc* td = file_.find_trunk_tensor(name);
    if (td == nullptr || d_trunk_slab_ == nullptr || td->offset_in_sec0 > trunk_slab_bytes_ ||
        td->bytes > trunk_slab_bytes_ - td->offset_in_sec0) return nullptr;
    size_t offset = static_cast<size_t>(td->offset_in_sec0);
    if (head_bytes_ && offset < head_offset_ + head_bytes_ && offset + td->bytes > head_offset_) return nullptr;
    if (head_bytes_ && offset >= head_offset_ + head_bytes_) offset -= head_bytes_;
    return d_trunk_slab_ + offset;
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
    if (opts.max_seq_len < 1 || opts.max_seq_len > EngineOptions::max_supported_context ||
        opts.max_seq_len > cfg.model_max_length || cfg.sliding_window_size < 1) {
        IK_LOG_ERROR("Engine", "Requested context exceeds the supported model window");
        return false;
    }
    if (cfg.num_hidden_layers < 1 || cfg.num_hidden_layers > 64 || cfg.hidden_size < 1 ||
        cfg.n_layers_per_attn_res_block < 1 || cfg.head_dim != 128 || cfg.hidden_size % 256 != 0 ||
        cfg.intermediate_size < 1 || cfg.intermediate_size % 128 != 0 ||
        cfg.num_attention_heads < 1 || cfg.num_key_value_heads < 1 ||
        cfg.num_attention_heads % cfg.num_key_value_heads != 0 ||
        cfg.d_rel < 1 || cfg.d_rel > 32 || cfg.rel_extent < 1 || cfg.sconv_kernel_size != 4 ||
        cfg.loop_core_start < 0 || cfg.loop_core_end <= cfg.loop_core_start ||
        cfg.loop_core_end > cfg.num_hidden_layers || cfg.loop_num_passes < 1 || cfg.loop_num_passes > 8 ||
        cfg.loop_gate_rank < 1 || cfg.loop_gate_rank > 64 || cfg.num_experts_per_tok < 1 ||
        cfg.num_experts_per_tok > 8 || cfg.n_routed_experts < cfg.num_experts_per_tok || cfg.n_routed_experts > 256) {
        IK_LOG_ERROR("Engine", "Unsupported Inkling-2-Mini model dimensions");
        return false;
    }
    const size_t page_mask = file_.page_size() - 1;
    for (const auto& entry : file_.expert_table()) {
        const size_t gu = expert_matrix_bytes(entry.gu_format, 2 * cfg.intermediate_size, cfg.hidden_size, true);
        const size_t down = expert_matrix_bytes(entry.d_format, cfg.hidden_size, cfg.intermediate_size, false);
        const size_t padded_bytes = (gu + down + page_mask) & ~page_mask;
        if (!gu || !down || entry.gu_bytes != gu || padded_bytes != entry.total_bytes ||
            ((entry.gu_format == QuantFormat::SF4) != (entry.d_format == QuantFormat::SF4))) {
            IK_LOG_ERROR("Engine", "Unsupported expert layout in ", cfg.build_tier,
                         " at payload offset ", entry.offset_in_sec3, ": ",
                         quant_format_name(entry.gu_format), "/", quant_format_name(entry.d_format),
                         ", expected ", gu, "/", padded_bytes, " bytes, found ",
                         entry.gu_bytes, "/", entry.total_bytes);
            return false;
        }
    }
    n_logical_layers_ = cfg.num_hidden_layers +
                        (cfg.loop_core_end - cfg.loop_core_start) * (cfg.loop_num_passes - 1);

    if (cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        IK_LOG_ERROR("Engine", "Failed to create CUDA compute stream");
        return false;
    }

    // 1. Load Section 0 (trunk tensors) into contiguous VRAM slab via Direct NVMe + Pinned DMA.
    trunk_slab_bytes_ = static_cast<size_t>(file_.sec0_size());
    const auto* head = file_.find_trunk_tensor("model.llm.unembed.weight");
    if (file_.layout() == StrataLayout::Page16K && cfg.build_tier == "SQ-20" && head &&
        head->format == QuantFormat::BF16 && cfg.vocab_size > 0 &&
        head->shape == std::vector<int64_t>{cfg.vocab_size, cfg.hidden_size} &&
        head->bytes == static_cast<uint64_t>(cfg.vocab_size) * cfg.hidden_size * 2 &&
        head->bytes % 256 == 0 &&
        head->offset_in_sec0 <= trunk_slab_bytes_ && head->bytes <= trunk_slab_bytes_ - head->offset_in_sec0) {
        const bool exclusive = std::none_of(file_.trunk_tensors().begin(), file_.trunk_tensors().end(),
            [&](const TrunkTensorDesc& t) {
                return &t != head && t.offset_in_sec0 < head->offset_in_sec0 + head->bytes &&
                       (t.offset_in_sec0 >= head->offset_in_sec0 || t.bytes > head->offset_in_sec0 - t.offset_in_sec0);
            });
        if (exclusive && ampere_head_.prepare(cfg.vocab_size, cfg.hidden_size)) {
            head_offset_ = static_cast<size_t>(head->offset_in_sec0);
            head_bytes_ = static_cast<size_t>(head->bytes);
        }
    }
    const size_t primary_trunk_bytes = trunk_slab_bytes_ - head_bytes_;
    IK_LOG_INFO("Engine", "Allocating VRAM trunk slab: ", (primary_trunk_bytes / (1024.0 * 1024.0)), " MiB");
    if (cudaMalloc(&d_trunk_slab_, primary_trunk_bytes) != cudaSuccess) {
        IK_LOG_ERROR("Engine", "cudaMalloc failed for trunk slab (", primary_trunk_bytes, " bytes)");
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
    // Disk reads stay sector-aligned. A tensor can start in the middle of a sector.
    const size_t head_end = head_offset_ + head_bytes_;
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
        const auto* src = static_cast<const uint8_t*>(h_bounce);
        const size_t end = done + n;
        const size_t split_begin = std::clamp(head_offset_, done, end);
        const size_t split_end = std::clamp(head_end, done, end);
        bool copied = true;
        if (done < split_begin)
            copied = cudaMemcpyAsync(d_trunk_slab_ + done, src, split_begin - done,
                                     cudaMemcpyHostToDevice, compute_stream_) == cudaSuccess;
        if (copied && split_begin < split_end)
            copied = ampere_head_.upload(split_begin - head_offset_, src + (split_begin - done),
                                         split_end - split_begin);
        if (copied && split_end < end)
            copied = cudaMemcpyAsync(d_trunk_slab_ + (split_end - head_bytes_), src + (split_end - done),
                                     end - split_end, cudaMemcpyHostToDevice, compute_stream_) == cudaSuccess;
        const auto complete = cudaStreamSynchronize(compute_stream_);
        if (!copied || complete != cudaSuccess) {
            IK_LOG_ERROR("Engine", "Trunk upload failed at section offset ", done);
            OsRuntime::free_pinned_aligned(h_bounce);
            unload();
            return false;
        }
    }
    OsRuntime::free_pinned_aligned(h_bounce);

    // Resolve per-layer trunk pointers
    const auto f32_weight = [this](const std::string& key) {
        return reinterpret_cast<const float*>(trunk_ptr(key));
    };
    const auto attention_projection = [this](const std::string& key, int rows, int width) -> AttentionProjection {
        const auto* tensor = file_.find_trunk_tensor(key);
        const auto* data = trunk_ptr(key);
        if (!data || !tensor || tensor->shape.size() != 2 || tensor->shape[0] != rows || tensor->shape[1] != width) {
            IK_LOG_ERROR("Engine", "Invalid attention projection shape or location: ", key);
            return {};
        }
        const auto elements = static_cast<size_t>(rows) * width;
        size_t bytes = 0;
        switch (tensor->format) {
        case QuantFormat::Q8_ROW: bytes = elements + static_cast<size_t>(rows) * sizeof(float); break;
        case QuantFormat::BF16: bytes = elements * sizeof(__nv_bfloat16); break;
        case QuantFormat::F32: bytes = elements * sizeof(float); break;
        default: break;
        }
        if (bytes == 0 || tensor->bytes != bytes) {
            IK_LOG_ERROR("Engine", "Invalid attention projection format or byte count: ", key);
            return {};
        }
        return {data, tensor->format};
    };
    const int model_width = cfg.hidden_size;
    const int query_width = cfg.num_attention_heads * cfg.head_dim;
    const int kv_width = cfg.num_key_value_heads * cfg.head_dim;
    layers_.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string pfx = "model.llm.layers." + std::to_string(l) + ".";
        auto& lw = layers_[static_cast<size_t>(l)];
        const bool local = cfg.is_local_layer[static_cast<size_t>(l)];
        if (local) {
            lw.input_norm.fill(f32_weight(pfx + "attn_norm.weight"));
        } else {
            lw.input_norm = {f32_weight(pfx + "q_input_norm.weight"), f32_weight(pfx + "k_input_norm.weight"),
                             f32_weight(pfx + "v_input_norm.weight")};
            lw.k_dynamic = f32_weight(pfx + "attn.k_sconv.weight_proj");
            lw.v_dynamic = f32_weight(pfx + "attn.v_sconv.weight_proj");
        }
        if (l > 0) lw.attn_queries = f32_weight("model.llm.attn_res.attn_queries." + std::to_string(l - 1));
        lw.mlp_query = f32_weight("model.llm.attn_res.mlp_queries." + std::to_string(l));
        lw.attn_sconv     = trunk_ptr(pfx + "attn_sconv.weight");
        lw.wq_du          = attention_projection(pfx + "attn.wq_du.weight", query_width, model_width);
        lw.wr_du          = attention_projection(pfx + "attn.wr_du.weight", cfg.num_attention_heads * cfg.d_rel, model_width);
        lw.rel_proj       = reinterpret_cast<const float*>(trunk_ptr(pfx + "attn.rel_logits_proj.proj"));
        const auto get_clip = [&](const char* suffix, int width, bool& shared) -> const float* {
            const std::string name = pfx + suffix;
            const auto* tensor = file_.find_trunk_tensor(name);
            if (!tensor || tensor->format != QuantFormat::F32) return nullptr;
            const size_t shared_bytes = static_cast<size_t>(width) * sizeof(float);
            shared = tensor->bytes == shared_bytes;
            if (!shared && tensor->bytes != shared_bytes * cfg.num_attention_heads) return nullptr;
            return reinterpret_cast<const float*>(trunk_ptr(name));
        };
        lw.q_scale = get_clip("attn.q_l2_clip.scale", cfg.head_dim, lw.q_scale_shared);
        lw.r_scale = get_clip("attn.rel_l2_clip.scale", cfg.d_rel, lw.r_scale_shared);
        lw.wk_dv          = attention_projection(pfx + "attn.wk_dv.weight", kv_width, model_width);
        lw.wv_dv          = attention_projection(pfx + "attn.wv_dv.weight", kv_width, model_width);
        lw.wo_ud          = attention_projection(pfx + "attn.wo_ud.weight", model_width, query_width);
        lw.gate_attn      = attention_projection(pfx + "attn.gate_attn.weight", query_width, model_width);
        lw.attn_sink_proj = trunk_ptr(pfx + "attn.attn_sink_proj.weight");
        lw.k_sconv        = trunk_ptr(pfx + (local ? "attn.k_sconv.weight" : "attn.k_sconv.static_w"));
        lw.v_sconv        = trunk_ptr(pfx + (local ? "attn.v_sconv.weight" : "attn.v_sconv.static_w"));
        lw.mlp_norm       = trunk_ptr(pfx + "mlp_norm.weight");
        lw.mlp_sconv      = trunk_ptr(pfx + "mlp_sconv.weight");
        lw.router_w       = trunk_ptr(pfx + "mlp.gate.weight");
        lw.router_b       = trunk_ptr(pfx + "mlp.gate.bias");
        if (l >= cfg.loop_core_start && l < cfg.loop_core_end) {
            const std::array names{"attn", "k", "v", "mlp"};
            for (size_t index = 0; index < names.size(); ++index) {
                const std::string controller = pfx + "controllers." + names[index];
                lw.controllers[index] = {f32_weight(controller + ".down_weight"),
                                         f32_weight(controller + ".forget_weight"),
                                         f32_weight(controller + ".gain_weight")};
                const auto& weights = lw.controllers[index];
                if (cfg.loop_num_passes > 1 && (!weights.down || !weights.forget || !weights.gain)) {
                    IK_LOG_ERROR("Engine", "Missing cross-pass controller: ", controller);
                    unload();
                    return false;
                }
            }
        }
        if ((l > 0 && !lw.attn_queries) || !lw.mlp_query || !lw.input_norm[0] || !lw.input_norm[1] ||
            !lw.input_norm[2] || !lw.attn_sconv || !lw.k_sconv || !lw.v_sconv || (!local && (!lw.k_dynamic || !lw.v_dynamic)) ||
            !lw.wq_du || !lw.wk_dv || !lw.wv_dv || !lw.wo_ud || !lw.wr_du || !lw.rel_proj || !lw.gate_attn ||
            !lw.attn_sink_proj || !lw.mlp_norm || !lw.mlp_sconv || !lw.router_w || !lw.router_b) {
            IK_LOG_ERROR("Engine", "Incomplete layer weights: ", l);
            unload();
            return false;
        }
    }
    const auto* embedding = file_.find_trunk_tensor("model.llm.embed.weight");
    if (!embedding || (embedding->format != QuantFormat::BF16 && embedding->format != QuantFormat::Q8_ROW)) return false;
    embed_fmt_ = embedding->format;
    d_embed_ = trunk_ptr("model.llm.embed.weight");
    d_embed_norm_ = trunk_ptr("model.llm.embed_norm.weight");
    d_final_norm_ = trunk_ptr("model.llm.norm.weight");
    d_final_query_ = f32_weight("model.llm.attn_res.output_query");
    d_cross_queries_ = f32_weight("model.llm.middle_cycle_cross_pass_queries");
    d_cross_kv_queries_ = f32_weight("model.llm.middle_cycle_cross_pass_kv_queries");
    if (const TrunkTensorDesc* un = file_.find_trunk_tensor("model.llm.unembed.weight")) {
        d_unembed_ = trunk_ptr("model.llm.unembed.weight");
        unembed_fmt_ = un->format;
    }
    if (!d_embed_ || !d_embed_norm_ || !d_final_norm_ || !d_final_query_ || (!d_unembed_ && !ampere_head_.active()) ||
        (unembed_fmt_ != QuantFormat::S6_K && unembed_fmt_ != QuantFormat::BF16) || (cfg.loop_num_passes > 1 && (!d_cross_queries_ || !d_cross_kv_queries_))) {
        IK_LOG_ERROR("Engine", "Incomplete model embedding, output or loop weights");
        unload();
        return false;
    }

    // 2. Allocate per-pass isolated K8V8 KV cache + SConv-4 states + scratchpads
    const int D = cfg.hidden_size;
    const int KV_dim = cfg.num_key_value_heads * cfg.head_dim;
    kv_offsets_.push_back(0);
    const auto add_slots = [&](int first, int end) {
        for (int layer = first; layer < end; ++layer) {
            const int capacity = cfg.is_local_layer[layer]
                ? std::min(cfg.sliding_window_size, opts.max_seq_len) : opts.max_seq_len;
            kv_offsets_.push_back(kv_offsets_.back() + static_cast<size_t>(capacity));
        }
    };
    add_slots(0, cfg.loop_core_start);
    for (int pass = 0; pass < cfg.loop_num_passes; ++pass) add_slots(cfg.loop_core_start, cfg.loop_core_end);
    add_slots(cfg.loop_core_end, cfg.num_hidden_layers);
    const size_t kv_scale_elems = kv_offsets_.back() * cfg.num_key_value_heads;
    const size_t kv_elems = kv_scale_elems * cfg.head_dim;

    const auto enabled = [](const char* name) {
        const char* value = std::getenv(name);
        return value && std::string_view(value) == "1";
    };
    const bool sqv2_20 = file_.layout() == StrataLayout::Page16K && cfg.build_tier == "SQ-20";
    const auto profile_flag = [&](const char* general, const char* sqv2) {
        return enabled(sqv2_20 && std::getenv(sqv2) ? sqv2 : general);
    };
    use_q8_tensor_cores_ = enabled("INKLING2_Q8_TENSOR_CORES");
    use_bf16_tensor_cores_ = profile_flag("INKLING2_BF16_TENSOR_CORES", "INKLING2_SQV2_20_BF16_TENSOR_CORES");
    if (profile_flag("INKLING2_CUDA_GRAPHS", "INKLING2_SQV2_20_CUDA_GRAPHS"))
        projection_graphs_.resize(n_logical_layers_);
    const auto q8_width = std::max(D, cfg.num_attention_heads * cfg.head_dim);
    const bool alloc_ok =
        (!use_q8_tensor_cores_ || (cuda_alloc_zero(&d_q8_codes_, q8_width) &&
                                   cuda_alloc_zero(&d_q8_scales_, q8_width / 64))) &&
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
        cuda_alloc_zero(&d_depth_, static_cast<size_t>(cfg.num_hidden_layers) * D) &&
        cuda_alloc_zero(&d_prior_depth_, static_cast<size_t>(cfg.num_hidden_layers) * D) &&
        cuda_alloc_zero(&d_prelude_, D) &&
        cuda_alloc_zero(&d_messages_, static_cast<size_t>(4) * D) &&
        cuda_alloc_zero(&d_sub_input_, static_cast<size_t>(3) * D) &&
        cuda_alloc_zero(&d_dynamic_taps_, static_cast<size_t>(2 * 4) * cfg.num_key_value_heads) &&
        cuda_alloc_zero(&d_norm_, D) &&
        cuda_alloc_zero(&d_quantized_input_, std::max(D, cfg.num_attention_heads * cfg.head_dim)) &&
        cuda_alloc_zero(&d_sconv_out_, D) &&
        cuda_alloc_zero(&d_q_, static_cast<size_t>(cfg.num_attention_heads) * cfg.head_dim) &&
        cuda_alloc_zero(&d_r_, static_cast<size_t>(cfg.num_attention_heads) * cfg.d_rel) &&
        cuda_alloc_zero(&d_rel_logits_, static_cast<size_t>(cfg.num_attention_heads) * cfg.rel_extent) &&
        cuda_alloc_zero(&d_k_, KV_dim) &&
        cuda_alloc_zero(&d_v_, KV_dim) &&
        cuda_alloc_zero(&d_gate_attn_, static_cast<size_t>(cfg.num_attention_heads) * cfg.head_dim) &&
        cuda_alloc_zero(&d_sink_logits_, cfg.num_attention_heads) &&
        cuda_alloc_zero(&d_attn_out_, static_cast<size_t>(cfg.num_attention_heads) * cfg.head_dim) &&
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
    size_t vram_budget = os_.recommended_vram_budget_bytes(opts.vram_reserve_mib);
    const auto live_hw = os_.probe_hardware();
    const size_t os_safe_ram = static_cast<size_t>(static_cast<double>(live_hw.ram_avail_bytes) * 0.55);
    size_t ram_budget = std::min(opts.ram_budget_mib * size_t{1024 * 1024}, os_safe_ram);
    const auto model_limit = [&](const char* general, const char* sq15, const char* sqv2) {
        if (sqv2_20 && std::getenv(sqv2)) return sqv2;
        if (cfg.build_tier == "SQ-15" && std::getenv(sq15)) return sq15;
        return general;
    };
    const char* vram_limit = model_limit("INKLING2_EXPERT_VRAM_MIB",
        "INKLING2_SQ15_EXPERT_VRAM_MIB", "INKLING2_SQV2_20_EXPERT_VRAM_MIB");
    const char* ram_limit = model_limit("INKLING2_EXPERT_RAM_MIB",
        "INKLING2_SQ15_EXPERT_RAM_MIB", "INKLING2_SQV2_20_EXPERT_RAM_MIB");
    if (!cap_expert_budget(vram_limit, vram_budget) || !cap_expert_budget(ram_limit, ram_budget)) return false;
    if (!expert_cache_.initialize(file_, vram_budget, ram_budget)) {
        unload();
        return false;
    }

    IK_LOG_INFO("Engine", "CUDA graph projections=", projection_graphs_.empty() ? "off" : "on",
                ", Q8_ROW INT8 Tensor Core=", use_q8_tensor_cores_ ? "on" : "off",
                ", BF16 Tensor Core=", use_bf16_tensor_cores_ ? "on" : "off");
    IK_LOG_INFO("Engine", "SC117 ", cfg.build_tier, " engine loaded and ready (max_seq=", opts.max_seq_len, ")");
    return true;
}

bool Inkling2Engine::execute_physical_layer(int layer_id, int logical_slot, int pos,
                                           int& depth_count, int prior_depth_count) {
    const auto& cfg = file_.config();
    const auto& lw = layers_[static_cast<size_t>(layer_id)];
    const int D = cfg.hidden_size;
    const int Q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int KV_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int FF = cfg.intermediate_size;

    const bool local = cfg.is_local_layer[static_cast<size_t>(layer_id)];
    const bool cross_pass = prior_depth_count >= 0;
    const auto apply_controller = [&](float* input, size_t index) {
        if (!cross_pass) return;
        const auto& weights = lw.controllers[index];
        kernels::launch_loop_controller_rank64(input, d_messages_ + index * D, weights.down,
            weights.forget, weights.gain, input, D, cfg.loop_gate_rank, compute_stream_);
    };
    const auto project = [&](AttentionProjection weights, const float* input, float* output, int rows, int columns) {
        switch (weights.format) {
        case QuantFormat::Q8_ROW:
            if (use_q8_tensor_cores_) {
                kernels::launch_gemv_q8_group_tc(weights.data, d_q8_codes_, d_q8_scales_,
                                                 output, rows, columns, compute_stream_);
                ++projection_stats_.q8_mma_launches;
            } else {
                kernels::launch_gemv_q8_row_f32(weights.data, d_quantized_input_, output, rows, columns, compute_stream_);
            }
            break;
        case QuantFormat::BF16:
            if (use_bf16_tensor_cores_ && columns % 16 == 0) {
                kernels::launch_gemv_bf16_tc(reinterpret_cast<const __nv_bfloat16*>(weights.data),
                                             input, output, rows, columns, compute_stream_);
                ++projection_stats_.bf16_mma_launches;
            } else {
                kernels::launch_gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(weights.data),
                                         input, output, rows, columns, compute_stream_);
            }
            break;
        case QuantFormat::F32:
            kernels::launch_gemv_f32(reinterpret_cast<const float*>(weights.data), nullptr,
                                    input, output, rows, columns, compute_stream_);
            break;
        default:
            break; // Only validated formats reach the forward pass.
        }
    };

    const auto project_inputs = [&] {
        if (cross_pass) {
            const auto offset = static_cast<size_t>(2 * (layer_id - cfg.loop_core_start)) * D;
            const std::array queries{d_cross_queries_ + offset, d_cross_kv_queries_ + offset,
                                     d_cross_kv_queries_ + offset + D, d_cross_queries_ + offset + D};
            for (size_t index = 0; index < queries.size(); ++index) {
                kernels::launch_depth_mix(d_prior_depth_, prior_depth_count, d_h_prev_pass_, queries[index],
                                          d_messages_ + index * D, D, compute_stream_);
            }
        }
        for (size_t index = 0; index < lw.input_norm.size(); ++index) {
            float* input = d_sub_input_ + index * D;
            if (lw.attn_queries) {
                const float* query = lw.attn_queries + (local ? 0 : index * D);
                kernels::launch_depth_mix(d_depth_, depth_count, d_h_, query, input, D, compute_stream_);
            } else {
                cudaMemcpyAsync(input, d_h_, D * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_);
            }
            apply_controller(input, index);
            kernels::launch_rmsnorm(input, lw.input_norm[index], d_norm_, D, cfg.rms_norm_eps, compute_stream_);
            const bool needs_q8 = index == 0
                ? (lw.wq_du.format == QuantFormat::Q8_ROW || lw.wr_du.format == QuantFormat::Q8_ROW ||
                   lw.gate_attn.format == QuantFormat::Q8_ROW)
                : (index == 1 ? lw.wk_dv : lw.wv_dv).format == QuantFormat::Q8_ROW;
            if (needs_q8)
                kernels::launch_round_q8_g64(d_norm_, d_quantized_input_, D, compute_stream_, d_q8_codes_, d_q8_scales_);
            if (index == 0) {
                project(lw.wq_du, d_norm_, d_q_, Q_dim, D);
                project(lw.wr_du, d_norm_, d_r_, cfg.num_attention_heads * cfg.d_rel, D);
                project(lw.gate_attn, d_norm_, d_gate_attn_, Q_dim, D);
                kernels::launch_gemv_f32(reinterpret_cast<const float*>(lw.attn_sink_proj), nullptr,
                                         d_norm_, d_sink_logits_, cfg.num_attention_heads, D, compute_stream_);
            } else {
                const bool key = index == 1;
                float* output = key ? d_k_ : d_v_;
                float* state = key ? d_sconv_k_ : d_sconv_v_;
                const auto* conv = reinterpret_cast<const float*>(key ? lw.k_sconv : lw.v_sconv);
                const auto* dynamic = key ? lw.k_dynamic : lw.v_dynamic;
                project(key ? lw.wk_dv : lw.wv_dv, d_norm_, output, KV_dim, D);
                if (dynamic) {
                    kernels::launch_gemv_f32(dynamic, nullptr, d_norm_, d_dynamic_taps_,
                                             cfg.num_key_value_heads * 4, D, compute_stream_);
                }
                kernels::launch_sconv4_step(output, conv, state + static_cast<size_t>(logical_slot) * KV_dim * 3,
                    output, KV_dim, compute_stream_, dynamic ? d_dynamic_taps_ : nullptr, cfg.num_key_value_heads);
            }
        }
    };
    if (projection_graphs_.empty()) {
        project_inputs();
    } else {
        // Each logical layer has fixed depth counts and persistent buffers across token positions.
        auto& slot = projection_graphs_[static_cast<size_t>(logical_slot)];
        auto& executable = slot.executable;
        if (!executable) {
            cudaGraph_t graph = nullptr;
            if (cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
            const auto before = projection_stats_;
            project_inputs();
            slot.q8_nodes = projection_stats_.q8_mma_launches - before.q8_mma_launches;
            slot.bf16_nodes = projection_stats_.bf16_mma_launches - before.bf16_mma_launches;
            projection_stats_ = before; // capture records work; launch executes it
            if (cudaStreamEndCapture(compute_stream_, &graph) != cudaSuccess || !graph) return false;
            const auto compiled = cudaGraphInstantiate(&executable, graph, 0);
            cudaGraphDestroy(graph);
            if (compiled != cudaSuccess) return false;
            ++projection_stats_.graph_builds;
        }
        if (cudaGraphLaunch(executable, compute_stream_) != cudaSuccess) return false;
        ++projection_stats_.graph_launches;
        projection_stats_.q8_mma_launches += slot.q8_nodes;
        projection_stats_.bf16_mma_launches += slot.bf16_nodes;
    }

    // Append to per-pass isolated K8V8 KV cache + FlashDecoding GQA
    const size_t ks_slot_off = kv_offsets_[logical_slot] * cfg.num_key_value_heads;
    const size_t kv_slot_off = ks_slot_off * cfg.head_dim;
    const int capacity = static_cast<int>(kv_offsets_[logical_slot + 1] - kv_offsets_[logical_slot]);

    kernels::launch_kv_append_k8v8(
        d_k_, d_v_,
        d_k_cache_ + kv_slot_off, d_k_scales_ + ks_slot_off,
        d_v_cache_ + kv_slot_off, d_v_scales_ + ks_slot_off,
        cfg.num_key_value_heads, cfg.head_dim, local ? pos % capacity : pos, capacity,
        cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, compute_stream_);

    const int win = local ? cfg.sliding_window_size : 0;
    float tau = 1.0f;
    if (win <= 0 && pos + 1 > cfg.log_scaling_n_floor) {
        tau += cfg.log_scaling_alpha * std::log(static_cast<float>(pos + 1) / cfg.log_scaling_n_floor);
    }
    kernels::launch_relative_logits(d_r_, lw.r_scale, lw.r_scale_shared, lw.rel_proj,
        d_rel_logits_, cfg.num_attention_heads, cfg.d_rel, cfg.rel_extent,
        cfg.rel_l2_clip_threshold, tau, compute_stream_);

    kernels::launch_gqa_decode_k8v8(
        d_q_, lw.q_scale, lw.q_scale_shared, d_rel_logits_, cfg.rel_extent, d_gate_attn_, d_sink_logits_,
        d_k_cache_ + kv_slot_off, d_k_scales_ + ks_slot_off,
        d_v_cache_ + kv_slot_off, d_v_scales_ + ks_slot_off,
        d_attn_out_,
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
        pos + 1, capacity, win,
        cfg.qk_l2_clip_threshold, tau, compute_stream_);

    if (lw.wo_ud.format == QuantFormat::Q8_ROW)
        kernels::launch_round_q8_g64(d_attn_out_, d_quantized_input_, Q_dim, compute_stream_, d_q8_codes_, d_q8_scales_);
    project(lw.wo_ud, d_attn_out_, d_proj_out_, D, Q_dim);
    kernels::launch_sconv4_step(d_proj_out_, reinterpret_cast<const float*>(lw.attn_sconv),
        d_sconv_attn_ + static_cast<size_t>(logical_slot) * D * 3, d_sconv_out_, D, compute_stream_);
    if (layer_id % cfg.n_layers_per_attn_res_block == 0) {
        cudaMemcpyAsync(d_depth_ + static_cast<size_t>(depth_count++) * D, d_h_, D * sizeof(float),
                        cudaMemcpyDeviceToDevice, compute_stream_);
        cudaMemcpyAsync(d_h_, d_sconv_out_, D * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_);
    } else {
        kernels::launch_weighted_add(d_h_, d_sconv_out_, 1.0f, D, compute_stream_);
    }

    kernels::launch_depth_mix(d_depth_, depth_count, d_h_, lw.mlp_query, d_sub_input_, D, compute_stream_);
    apply_controller(d_sub_input_, 3);
    kernels::launch_rmsnorm(d_sub_input_, reinterpret_cast<const float*>(lw.mlp_norm), d_norm_, D,
                            cfg.rms_norm_eps, compute_stream_);

    if (lw.router_w) {
        kernels::launch_gemv_f32(reinterpret_cast<const float*>(lw.router_w),
                                 nullptr, d_norm_, d_router_logits_, cfg.n_routed_experts, D, compute_stream_);
        kernels::launch_moe_top8_route(d_router_logits_, reinterpret_cast<const float*>(lw.router_b),
                                       d_top_ids_, d_top_weights_,
                                       cfg.n_routed_experts, cfg.num_experts_per_tok,
                                       cfg.route_scale, compute_stream_);

        const auto ids_copy = cudaMemcpyAsync(h_top_ids_, d_top_ids_, cfg.num_experts_per_tok * sizeof(int),
                                              cudaMemcpyDeviceToHost, compute_stream_);
        const auto weights_copy = cudaMemcpyAsync(h_top_weights_, d_top_weights_, cfg.num_experts_per_tok * sizeof(float),
                                                  cudaMemcpyDeviceToHost, compute_stream_);
        const auto routed = cudaStreamSynchronize(compute_stream_);
        if (ids_copy != cudaSuccess || weights_copy != cudaSuccess || routed != cudaSuccess) {
            IK_LOG_ERROR("Engine", "Could not read MoE routing results at layer ", layer_id);
            return false;
        }

        const uint8_t* exp_ptrs[8]{};
        const ExpertIndexEntry* exp_descs[8]{};
        if (!expert_cache_.acquire_experts(layer_id, h_top_ids_, cfg.num_experts_per_tok,
                                           compute_stream_, exp_ptrs, exp_descs)) {
            return false;
        }

        cudaMemsetAsync(d_proj_out_, 0, D * sizeof(float), compute_stream_);
        kernels::launch_round_q8_g64(d_norm_, d_quantized_input_, D, compute_stream_);
        for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
            const uint8_t* body = exp_ptrs[k];
            const uint8_t* dn_ptr = body + exp_descs[k]->gu_bytes;
            const float* outer_scales = reinterpret_cast<const float*>(body);
            const __half* feature_scales = nullptr;

            // Gate + Up projection
            if (exp_descs[k]->gu_format == QuantFormat::SF4) {
                kernels::launch_gemv_sf4_nvfp4(body + 4 * sizeof(float), outer_scales, 0,
                    d_norm_, d_exp_gu_, FF * 2, D, compute_stream_);
            } else if (exp_descs[k]->gu_format == QuantFormat::MX8) {
                kernels::launch_gemv_mx8(body, d_norm_, d_exp_gu_, FF * 2, D, compute_stream_);
            } else {
                const int bpw = expert_bits(exp_descs[k]->gu_format);
                feature_scales = reinterpret_cast<const __half*>(body);
                kernels::launch_gemv_strata_quant(body + FF * sizeof(__half), bpw, 1,
                    d_quantized_input_, d_exp_gu_, FF * 2, D, compute_stream_);
            }

            // Softcapped SwiGLU
            kernels::launch_softcap_swiglu(d_exp_gu_, feature_scales, d_exp_hidden_, FF,
                                           cfg.mlp_gate_softcap, cfg.mlp_up_softcap, compute_stream_);

            // Down projection
            if (exp_descs[k]->d_format == QuantFormat::SF4) {
                kernels::launch_gemv_sf4_nvfp4(dn_ptr, outer_scales, 2, d_exp_hidden_,
                    d_exp_down_, D, FF, compute_stream_);
            } else if (exp_descs[k]->d_format == QuantFormat::MX8) {
                kernels::launch_gemv_mx8(dn_ptr, d_exp_hidden_, d_exp_down_, D, FF, compute_stream_);
            } else {
                const int bpw = expert_bits(exp_descs[k]->d_format);
                kernels::launch_round_q8_g64(d_exp_hidden_, d_exp_hidden_, FF, compute_stream_);
                kernels::launch_gemv_strata_quant(dn_ptr, bpw, 2, d_exp_hidden_, d_exp_down_,
                    D, FF, compute_stream_);
            }

            kernels::launch_weighted_add(d_proj_out_, d_exp_down_, h_top_weights_[k], D, compute_stream_);
        }
        kernels::launch_sconv4_step(d_proj_out_, reinterpret_cast<const float*>(lw.mlp_sconv),
            d_sconv_mlp_ + static_cast<size_t>(logical_slot) * D * 3, d_sconv_out_, D, compute_stream_);
        kernels::launch_weighted_add(d_h_, d_sconv_out_, 1.0f, D, compute_stream_);
    }

    return true;
}

bool Inkling2Engine::reset_sequence() {
    forget_prompt();
    // Attention only reads KV entries through the current position. The causal
    // convolutions also read the preceding three activations at position zero.
    const auto& cfg = file_.config();
    const size_t slots = static_cast<size_t>(n_logical_layers_) * 3 * sizeof(float);
    const size_t hidden = slots * cfg.hidden_size;
    const size_t kv = slots * cfg.num_key_value_heads * cfg.head_dim;
    return cudaMemsetAsync(d_sconv_attn_, 0, hidden, compute_stream_) == cudaSuccess &&
           cudaMemsetAsync(d_sconv_mlp_, 0, hidden, compute_stream_) == cudaSuccess &&
           cudaMemsetAsync(d_sconv_k_, 0, kv, compute_stream_) == cudaSuccess &&
           cudaMemsetAsync(d_sconv_v_, 0, kv, compute_stream_) == cudaSuccess;
}

bool Inkling2Engine::copy_prefix_convolutions(bool restore) {
    const auto& cfg = file_.config();
    const size_t slots = static_cast<size_t>(n_logical_layers_) * 3;
    const size_t hidden = slots * cfg.hidden_size;
    const size_t kv = slots * cfg.num_key_value_heads * cfg.head_dim;
    const std::array<float*, 4> live{d_sconv_attn_, d_sconv_mlp_, d_sconv_k_, d_sconv_v_};
    const std::array<size_t, 4> counts{hidden, hidden, kv, kv};
    size_t offset = 0;
    for (size_t i = 0; i < live.size(); ++i) {
        float* saved = d_prefix_conv_ + offset;
        if (cudaMemcpyAsync(restore ? live[i] : saved, restore ? saved : live[i],
                            counts[i] * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_) != cudaSuccess)
            return false;
        offset += counts[i];
    }
    return true;
}

bool Inkling2Engine::prefill(const std::vector<int>& tokens, int max_new, bool reuse, int& next, size_t& reused) {
    reused = 0;
    if (tokens.empty() || max_new <= 0 || max_new >= opts_.max_seq_len ||
        tokens.size() > static_cast<size_t>(opts_.max_seq_len - max_new)) return false;
    const auto& cfg = file_.config();
    const bool chips = file_.layout() == StrataLayout::Page16K && cfg.build_tier == "SQ-20";
    // Keep KV in its original slots. Reserve for the entire generation before allowing reuse
    // so neither this decode nor the preceding one can wrap the local attention rings.
    const size_t prefix = tokens.size() - 1;
    bool cache = reuse && chips && prefix > 0 && cfg.sliding_window_size > 0 &&
                 tokens.size() + static_cast<size_t>(max_new) <= static_cast<size_t>(cfg.sliding_window_size);
    if (cache && !d_prefix_conv_) {
        const size_t floats = static_cast<size_t>(n_logical_layers_) * 6 *
            (cfg.hidden_size + cfg.num_key_value_heads * cfg.head_dim);
        const auto status = cudaMalloc(&d_prefix_conv_, floats * sizeof(float));
        if (status == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            cache = false;
        } else if (status != cudaSuccess) return false;
    }
    if (cache && !prefix_tokens_.empty() && prefix_tokens_.size() <= prefix &&
        std::equal(prefix_tokens_.begin(), prefix_tokens_.end(), tokens.begin())) {
        if (!copy_prefix_convolutions(true)) return false;
        reused = prefix_tokens_.size();
    } else if (!reset_sequence()) return false;

    for (size_t i = reused; i < prefix; ++i) {
        // Only the final prompt position contributes logits to the generation protocol.
        const int pos = static_cast<int>(i);
        if (chips) {
            int depth_count = 0;
            if (!advance_hidden(tokens[i], pos, depth_count)) return false;
        } else if (!forward_step(tokens[i], pos, &next)) return false;
    }
    if (cache && reused < prefix) {
        if (!copy_prefix_convolutions(false)) return false;
        prefix_tokens_.assign(tokens.begin(), tokens.end() - 1);
    }
    return forward_step(tokens.back(), static_cast<int>(prefix), &next);
}

bool Inkling2Engine::forward_step(int token_id, int pos, int* out_next_token) {
    if (!prefix_tokens_.empty() &&
        (pos < static_cast<int>(prefix_tokens_.size()) || pos >= file_.config().sliding_window_size))
        forget_prompt();
    int depth_count = 0;
    return advance_hidden(token_id, pos, depth_count) && project_output(depth_count, out_next_token);
}

bool Inkling2Engine::advance_hidden(int token_id, int pos, int& depth_count) {
    const auto& cfg = file_.config();
    const int D = cfg.hidden_size;

    if (!compute_stream_ || token_id < 0 || token_id >= cfg.unpadded_vocab_size || pos < 0 || pos >= opts_.max_seq_len) {
        return false;
    }
    const auto lookup = embed_fmt_ == QuantFormat::BF16 ? kernels::launch_embed_bf16_lookup : kernels::launch_embed_q8_row_lookup;
    lookup(d_embed_, reinterpret_cast<const float*>(d_embed_norm_),
        d_h_, token_id, cfg.vocab_size, D, cfg.rms_norm_eps, compute_stream_);

    int logical_slot = 0;
    depth_count = 0;

    // Stage 1: Prelude (Layers 0..5)
    for (int l = 0; l < cfg.loop_core_start; ++l) {
        if (!execute_physical_layer(l, logical_slot++, pos, depth_count, -1)) return false;
    }

    // Stage 2: 3-Pass Looped Core (Layers 6..17 x 3 passes = 36 logical layers)
    const int prelude_depth = depth_count;
    cudaMemcpyAsync(d_prelude_, d_h_, D * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_);
    for (int pass = 0; pass < cfg.loop_num_passes; ++pass) {
        int prior_count = -1;
        if (pass > 0) {
            prior_count = std::max(0, depth_count - prelude_depth - 1);
            if (prior_count > 0) {
                const auto start = static_cast<size_t>(prelude_depth + 1) * D;
                cudaMemcpyAsync(d_prior_depth_, d_depth_ + start, static_cast<size_t>(prior_count) * D * sizeof(float),
                                cudaMemcpyDeviceToDevice, compute_stream_);
            }
            cudaMemcpyAsync(d_h_prev_pass_, d_h_, D * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_);
            cudaMemcpyAsync(d_h_, d_prelude_, D * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_);
            depth_count = prelude_depth;
        }
        for (int l = cfg.loop_core_start; l < cfg.loop_core_end; ++l) {
            if (!execute_physical_layer(l, logical_slot++, pos, depth_count, prior_count)) return false;
        }
    }

    // Stage 3: Coda (Layers 18..23)
    for (int l = cfg.loop_core_end; l < cfg.num_hidden_layers; ++l) {
        if (!execute_physical_layer(l, logical_slot++, pos, depth_count, -1)) return false;
    }

    return cudaGetLastError() == cudaSuccess;
}

bool Inkling2Engine::project_output(int depth_count, int* out_next_token) {
    const auto& cfg = file_.config();
    const int D = cfg.hidden_size;
    // Final RMSNorm + Unembed + Softcapping + Argmax
    kernels::launch_depth_mix(d_depth_, depth_count, d_h_, d_final_query_, d_sub_input_, D, compute_stream_);
    if (lora_adapter_.is_active()) {
        lora_adapter_.apply_residual_device(d_sub_input_, static_cast<uint32_t>(D), compute_stream_);
    }
    kernels::launch_rmsnorm(d_sub_input_, reinterpret_cast<const float*>(d_final_norm_), d_norm_, D,
                            cfg.rms_norm_eps, compute_stream_);
    if (ampere_head_.active()) {
        if (!ampere_head_.project(d_norm_, d_logits_, compute_stream_)) return false;
    } else if (unembed_fmt_ == QuantFormat::BF16) {
        kernels::launch_gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(d_unembed_), d_norm_, d_logits_,
                                  cfg.vocab_size, D, compute_stream_);
    } else {
        kernels::launch_gemv_strata_quant(d_unembed_, 6, 1, d_norm_, d_logits_, cfg.vocab_size, D, compute_stream_);
    }
    kernels::launch_logit_softcap(d_logits_, cfg.vocab_size, cfg.final_logit_softcapping, compute_stream_);
    kernels::launch_argmax(d_logits_, d_next_token_, cfg.unpadded_vocab_size, compute_stream_);
    const cudaError_t copy = cudaMemcpyAsync(h_next_token_, d_next_token_, sizeof(int),
                                             cudaMemcpyDeviceToHost, compute_stream_);
    const cudaError_t synchronized = cudaStreamSynchronize(compute_stream_);
    if (copy != cudaSuccess || synchronized != cudaSuccess) {
        const cudaError_t error = copy != cudaSuccess ? copy : synchronized;
        IK_LOG_ERROR("Engine", "Could not read output token: ", cudaGetErrorString(error));
        return false;
    }
    if (*h_next_token_ < 0 || *h_next_token_ >= cfg.unpadded_vocab_size) {
        IK_LOG_ERROR("Engine", "No finite output logit");
        return false;
    }
    if (out_next_token) *out_next_token = *h_next_token_;

    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        IK_LOG_ERROR("Engine", "CUDA error during forward_step: ", cudaGetErrorString(ce));
        return false;
    }
    return true;
}

bool Inkling2Engine::select_allowed_token(const std::vector<int>& allowed, int& next) const {
    const int vocab = file_.config().unpadded_vocab_size;
    if (!d_logits_ || allowed.empty() || std::any_of(allowed.begin(), allowed.end(),
        [vocab](int id) { return id < 0 || id >= vocab; })) return false;
    if (std::find(allowed.begin(), allowed.end(), next) != allowed.end()) return true;
    if (allowed.size() == 1) {
        next = allowed.front();
        return true;
    }
    // forward_step has synchronised the stream. Only a branching header that
    // rejects the unconstrained argmax needs this host copy (under 1 MiB for SC117).
    std::vector<float> logits(static_cast<size_t>(vocab));
    if (cudaMemcpy(logits.data(), d_logits_, logits.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    int best = -1;
    for (const int id : allowed) {
        if (std::isfinite(logits[id]) && (best < 0 || logits[id] > logits[best] ||
            (logits[id] == logits[best] && id < best))) best = id;
    }
    if (best < 0) return false;
    next = best;
    return true;
}

bool Inkling2Engine::benchmark_decode(int n_tokens, DecodeBenchmarkResult& out, const std::vector<int>& replay) {
    if (!replay.empty() && replay.size() != static_cast<size_t>(n_tokens)) return false;
    out = DecodeBenchmarkResult{};
    // Warmup 1 step
    int tok = 1;
    if (!forward_step(tok, 0, &tok)) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_tokens; ++i) {
        int next_tok = 0;
        if (!forward_step(replay.empty() ? tok : replay[static_cast<size_t>(i)], i + 1, &next_tok)) {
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
