#pragma once

#include "inkling2/os_runtime.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling2 {

enum class QuantFormat : uint8_t {
    Unknown = 0,
    F32     = 1,
    BF16    = 2,
    Q8_ROW  = 3,
    S6_K    = 4,
    SF4     = 15,  // Native Blackwell NVFP4 (E2M1 + UE4M3 block-16 + FP32 scale2)
    S3_K    = 5,   // sec[2] code 3
    S2_K    = 6,   // sec[2] code 2
    MX8     = 16,
    S5_K    = 9,
    S4_K    = 7,
    S8_0    = 8,
};

const char* quant_format_name(QuantFormat fmt) noexcept;
QuantFormat parse_quant_format(const std::string& s) noexcept;
QuantFormat expert_code_to_format(uint8_t code) noexcept;

enum class StrataLayout : uint8_t {
    Page4K  = 0,
    Page16K = 1,
};

struct StrataSectionDesc {
    uint64_t id = 0;
    uint64_t flags = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    std::array<uint8_t, 32> sha256{};
};

struct StrataHeaderInfo {
    StrataLayout layout = StrataLayout::Page4K;
    uint32_t page_size = 4096;
    uint32_t section_table_offset = 16;
    uint16_t tile_layout_id = 0;
    uint16_t format_version = 0;
    uint16_t profile = 0;
    uint16_t num_sections = 0;
    std::array<StrataSectionDesc, 6> sections{};
};

/// Parse a 4 KiB .strata header frame supporting both 4 KiB (0x10) and 16 KiB (0x20, SQv2) layouts.
bool parse_strata_header_frame(const uint8_t* frame,
                               size_t frame_len,
                               uint64_t file_size,
                               StrataHeaderInfo& out,
                               std::string& err);

struct TrunkTensorDesc {
    std::string name;
    QuantFormat format = QuantFormat::Unknown;
    std::vector<int64_t> shape;
    uint64_t offset_in_sec0 = 0;
    uint64_t bytes = 0;
};

struct ExpertIndexEntry {
    uint16_t priority_rank = 0;
    QuantFormat gu_format = QuantFormat::Unknown;
    QuantFormat d_format = QuantFormat::Unknown;
    uint64_t offset_in_sec3 = 0;  // 4096-byte aligned
    uint32_t total_bytes = 0;     // 4096-byte aligned blob size
    uint32_t gu_bytes = 0;        // Gate+Up bytes; Down starts at offset + gu_bytes
};

struct Inkling2Config {
    std::string format_version;
    std::string build_tier;  // SQ-10, SQ-15, SQ-20
    std::string arch;        // inkling2_loop
    int hidden_size = 2304;
    int num_hidden_layers = 24;
    int vocab_size = 201024;
    int unpadded_vocab_size = 200058;
    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int sliding_window_size = 1024;
    int model_max_length = 4096; // Older manifests retain the original supported length.
    int sconv_kernel_size = 4;
    int n_layers_per_attn_res_block = 6;
    int n_routed_experts = 128;
    int num_experts_per_tok = 8;
    int intermediate_size = 1152;
    float rms_norm_eps = 1e-6f;
    float qk_l2_clip_threshold = 22.627417f;
    float rel_l2_clip_threshold = 8.0f;
    float log_scaling_n_floor = 8192.0f;
    float log_scaling_alpha = 0.1f;
    float final_logit_softcapping = 30.0f;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;
    // 3-pass Looped Transformer configuration
    int loop_core_start = 6;
    int loop_core_end = 18;
    int loop_num_passes = 3;
    int loop_gate_rank = 64;
    std::vector<bool> is_local_layer;  // size 24
};

/// Native .strata v1.1 container reader supporting SC117 Inkling-2-Mini SQ-10 / SQ-15 / SQ-20.
class StrataFile {
public:
    StrataFile() = default;
    ~StrataFile() = default;

    StrataFile(const StrataFile&) = delete;
    StrataFile& operator=(const StrataFile&) = delete;

    bool open(const std::string& path, bool verify_manifest_sha256 = true);

    const std::string& path() const noexcept { return path_; }
    const Inkling2Config& config() const noexcept { return config_; }
    StrataLayout layout() const noexcept { return header_info_.layout; }
    uint32_t page_size() const noexcept { return header_info_.page_size; }
    uint16_t tile_layout_id() const noexcept { return header_info_.tile_layout_id; }
    const std::vector<StrataSectionDesc>& sections() const noexcept { return sections_; }
    const std::vector<TrunkTensorDesc>& trunk_tensors() const noexcept { return trunk_tensors_; }
    const std::vector<ExpertIndexEntry>& expert_table() const noexcept { return expert_table_; }
    const DirectNvmeReader& reader() const noexcept { return reader_; }

    const TrunkTensorDesc* find_trunk_tensor(const std::string& name) const noexcept;
    const ExpertIndexEntry& expert_entry(int layer, int expert_id) const;

    // Legacy accessor names refer to the trunk and expert payload. Their wire section IDs are 1 and 4.
    uint64_t sec0_file_offset() const noexcept { return sections_.size() > 1 ? sections_[1].offset : 0; }
    uint64_t sec0_size() const noexcept { return sections_.size() > 1 ? sections_[1].size : 0; }
    uint64_t sec3_file_offset() const noexcept { return sections_.size() > 4 ? sections_[4].offset : 0; }
    uint64_t sec3_size() const noexcept { return sections_.size() > 4 ? sections_[4].size : 0; }

    /// Read raw trunk tensor bytes from Section 0.
    bool read_trunk_tensor(const TrunkTensorDesc& desc, void* dst) const;

private:
    bool decompress_zstd(const uint8_t* src, size_t src_sz, std::string& out_json) const;
    bool parse_manifest_json(const std::string& json_text);

    std::string path_;
    DirectNvmeReader reader_;
    StrataHeaderInfo header_info_{};
    Inkling2Config config_;
    std::vector<StrataSectionDesc> sections_;
    std::vector<TrunkTensorDesc> trunk_tensors_;
    std::unordered_map<std::string, size_t> trunk_by_name_;
    std::vector<ExpertIndexEntry> expert_table_;
};

}  // namespace inkling2
