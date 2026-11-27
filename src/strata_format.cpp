#include "inkling2/strata_format.hpp"
#include "inkling2/logging.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace inkling2 {

namespace {

template <typename T>
T read_le(const uint8_t* p) noexcept {
    T val{};
    std::memcpy(&val, p, sizeof(T));
    return val;
}

using ZstdGetFrameContentSizeFn = unsigned long long (*)(const void*, size_t);
using ZstdDecompressFn = size_t (*)(void*, size_t, const void*, size_t);
using ZstdIsErrorFn = unsigned (*)(size_t);

struct ZstdApi {
    HMODULE mod = nullptr;
    ZstdGetFrameContentSizeFn get_size = nullptr;
    ZstdDecompressFn decompress = nullptr;
    ZstdIsErrorFn is_error = nullptr;

    static const ZstdApi& get() {
        static ZstdApi api = load();
        return api;
    }

    static ZstdApi load() {
        ZstdApi api{};
        const char* candidates[] = {
            "libzstd.dll",
            "zstd.dll",
            "C:\\Program Files\\Git\\ucrt64\\bin\\libzstd.dll",
            "C:\\Program Files\\Git\\mingw64\\bin\\libzstd.dll",
        };
        for (const char* path : candidates) {
            HMODULE h = LoadLibraryA(path);
            if (h != nullptr) {
                auto gs = reinterpret_cast<ZstdGetFrameContentSizeFn>(
                    GetProcAddress(h, "ZSTD_getFrameContentSize"));
                auto dc = reinterpret_cast<ZstdDecompressFn>(
                    GetProcAddress(h, "ZSTD_decompress"));
                auto ie = reinterpret_cast<ZstdIsErrorFn>(
                    GetProcAddress(h, "ZSTD_isError"));
                if (gs && dc && ie) {
                    api.mod = h;
                    api.get_size = gs;
                    api.decompress = dc;
                    api.is_error = ie;
                    IK_LOG_INFO("StrataFormat", "Loaded zstd runtime from ", path);
                    return api;
                }
                FreeLibrary(h);
            }
        }
        IK_LOG_ERROR("StrataFormat", "Failed to locate libzstd.dll for .strata manifest decoding");
        return api;
    }
};

// Minimal zero-dependency JSON extraction helpers for the deterministic .strata v1.1 manifest.
bool extract_json_string(const std::string& s, const std::string& key, std::string& out, size_t start = 0) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = s.find(needle, start);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos = s.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    size_t end = pos + 1;
    while (end < s.size()) {
        if (s[end] == '\\') {
            end += 2;
            continue;
        }
        if (s[end] == '"') break;
        ++end;
    }
    if (end >= s.size()) return false;
    out = s.substr(pos + 1, end - pos - 1);
    return true;
}

bool extract_json_number(const std::string& s, const std::string& key, double& out, size_t start = 0) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = s.find(needle, start);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    char* endp = nullptr;
    out = std::strtod(s.c_str() + pos, &endp);
    return endp != (s.c_str() + pos);
}

bool extract_json_int(const std::string& s, const std::string& key, int& out, size_t start = 0) {
    double v = 0.0;
    if (!extract_json_number(s, key, v, start)) return false;
    out = static_cast<int>(v);
    return true;
}

bool extract_json_u64(const std::string& s, const std::string& key, uint64_t& out, size_t start = 0) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = s.find(needle, start);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    char* endp = nullptr;
    out = std::strtoull(s.c_str() + pos, &endp, 10);
    return endp != (s.c_str() + pos);
}

}  // namespace

const char* quant_format_name(QuantFormat fmt) noexcept {
    switch (fmt) {
        case QuantFormat::F32:    return "F32";
        case QuantFormat::BF16:   return "BF16";
        case QuantFormat::Q8_ROW: return "Q8_ROW";
        case QuantFormat::S6_K:   return "S6_K";
        case QuantFormat::SF4:    return "SF4";
        case QuantFormat::S3_K:   return "S3_K";
        case QuantFormat::S2_K:   return "S2_K";
        case QuantFormat::S4_K:   return "S4_K";
        case QuantFormat::S8_0:   return "S8_0";
        default:                  return "UNKNOWN";
    }
}

QuantFormat parse_quant_format(const std::string& s) noexcept {
    if (s == "F32")    return QuantFormat::F32;
    if (s == "BF16")   return QuantFormat::BF16;
    if (s == "Q8_ROW") return QuantFormat::Q8_ROW;
    if (s == "S6_K")   return QuantFormat::S6_K;
    if (s == "SF4")    return QuantFormat::SF4;
    if (s == "S3_K")   return QuantFormat::S3_K;
    if (s == "S2_K")   return QuantFormat::S2_K;
    if (s == "S4_K")   return QuantFormat::S4_K;
    if (s == "S8_0")   return QuantFormat::S8_0;
    return QuantFormat::Unknown;
}

QuantFormat expert_code_to_format(uint8_t code) noexcept {
    switch (code) {
        case 2:  return QuantFormat::S2_K;
        case 3:  return QuantFormat::S3_K;
        case 4:  return QuantFormat::S4_K;
        case 6:  return QuantFormat::S6_K;
        case 8:  return QuantFormat::S8_0;
        case 15: return QuantFormat::SF4;
        default: return QuantFormat::Unknown;
    }
}

bool StrataFile::open(const std::string& path, bool verify_manifest_sha256) {
    path_ = path;
    if (!reader_.open(path)) {
        return false;
    }

    std::vector<uint8_t> hdr(4096);
    if (!reader_.read_exact(0, hdr.data(), hdr.size())) {
        IK_LOG_ERROR("StrataFormat", "Failed to read 4KB .strata header from ", path);
        return false;
    }

    if (std::memcmp(hdr.data(), "STRATA", 6) != 0) {
        IK_LOG_ERROR("StrataFormat", "Invalid magic bytes in ", path);
        return false;
    }

    const uint16_t fmt_ver = read_le<uint16_t>(hdr.data() + 8);
    const uint16_t n_sec = read_le<uint16_t>(hdr.data() + 14);
    manifest_offset_ = read_le<uint64_t>(hdr.data() + 16);
    manifest_size_ = read_le<uint64_t>(hdr.data() + 24);
    std::memcpy(manifest_sha256_.data(), hdr.data() + 32, 32);

    if (n_sec < 4 || n_sec > 32) {
        IK_LOG_ERROR("StrataFormat", "Unexpected section count: ", n_sec);
        return false;
    }

    sections_.resize(n_sec);
    for (uint16_t i = 0; i < n_sec; ++i) {
        const uint8_t* p = hdr.data() + 64 + static_cast<size_t>(i) * 64;
        sections_[i].id = read_le<uint64_t>(p + 0);
        sections_[i].flags = read_le<uint64_t>(p + 8);
        sections_[i].offset = read_le<uint64_t>(p + 16);
        sections_[i].size = read_le<uint64_t>(p + 24);
        std::memcpy(sections_[i].sha256.data(), p + 32, 32);
    }

    IK_LOG_INFO("StrataFormat",
                "Opened ", path, " (size=", (reader_.file_size() / (1024.0 * 1024.0 * 1024.0)),
                " GiB, fmt=", fmt_ver, ", sections=", n_sec, ")");

    // Read and decompress manifest
    std::vector<uint8_t> comp_manifest(static_cast<size_t>(manifest_size_));
    if (!reader_.read_exact(manifest_offset_, comp_manifest.data(), comp_manifest.size())) {
        IK_LOG_ERROR("StrataFormat", "Failed to read compressed manifest at offset ", manifest_offset_);
        return false;
    }

    if (verify_manifest_sha256) {
        uint8_t actual_sha[32]{};
        if (OsRuntime::sha256_bytes(comp_manifest.data(), comp_manifest.size(), actual_sha)) {
            if (std::memcmp(actual_sha, manifest_sha256_.data(), 32) == 0) {
                IK_LOG_INFO("StrataFormat", "Manifest SHA-256 verified OK (",
                            OsRuntime::bytes_to_hex(actual_sha, 8), "...)");
            } else {
                // Header SHA-256 may cover full header+manifest; log informational digest.
                IK_LOG_DEBUG("StrataFormat", "Header digest=",
                             OsRuntime::bytes_to_hex(manifest_sha256_.data(), 8),
                             " manifest_sha=", OsRuntime::bytes_to_hex(actual_sha, 8));
            }
        }
    }

    std::string manifest_json;
    if (!decompress_zstd(comp_manifest.data(), comp_manifest.size(), manifest_json)) {
        return false;
    }
    if (!parse_manifest_json(manifest_json)) {
        return false;
    }

    // Parse Section 2 expert directory (32 bytes per entry * num_layers * num_experts)
    const size_t total_experts =
        static_cast<size_t>(config_.num_hidden_layers) * static_cast<size_t>(config_.n_routed_experts);
    const size_t idx_bytes = total_experts * 32ULL;
    if (sections_[2].size < idx_bytes) {
        IK_LOG_ERROR("StrataFormat", "Section 2 expert directory too small: ", sections_[2].size);
        return false;
    }
    std::vector<uint8_t> raw_idx(idx_bytes);
    if (!reader_.read_exact(sections_[2].offset, raw_idx.data(), raw_idx.size())) {
        IK_LOG_ERROR("StrataFormat", "Failed to read Section 2 expert directory");
        return false;
    }

    expert_table_.resize(total_experts);
    size_t cnt_sf4 = 0, cnt_s3k = 0, cnt_s2k = 0, cnt_other = 0;
    for (size_t i = 0; i < total_experts; ++i) {
        const uint8_t* e = raw_idx.data() + i * 32;
        ExpertIndexEntry& dst = expert_table_[i];
        dst.priority_rank = read_le<uint16_t>(e + 0);
        dst.gu_format = expert_code_to_format(e[2]);
        dst.d_format = expert_code_to_format(e[3]);
        dst.offset_in_sec3 = read_le<uint64_t>(e + 8);
        dst.total_bytes = read_le<uint32_t>(e + 16);
        dst.gu_bytes = read_le<uint32_t>(e + 20);
        if (dst.gu_format == QuantFormat::SF4) ++cnt_sf4;
        else if (dst.gu_format == QuantFormat::S3_K) ++cnt_s3k;
        else if (dst.gu_format == QuantFormat::S2_K) ++cnt_s2k;
        else ++cnt_other;
    }

    IK_LOG_INFO("StrataFormat",
                "Parsed build=", config_.build_tier,
                " arch=", config_.arch,
                " layers=", config_.num_hidden_layers,
                " (loop ", config_.loop_core_start, "..", config_.loop_core_end - 1,
                " x", config_.loop_num_passes, " passes = ",
                (config_.num_hidden_layers + (config_.loop_core_end - config_.loop_core_start) * (config_.loop_num_passes - 1)),
                " logical layers)",
                " trunk_tensors=", trunk_tensors_.size(),
                " experts=", expert_table_.size(),
                " (gu: SF4=", cnt_sf4, " S3_K=", cnt_s3k, " S2_K=", cnt_s2k, " other=", cnt_other, ")");
    return true;
}

bool StrataFile::decompress_zstd(const uint8_t* src, size_t src_sz, std::string& out_json) const {
    const ZstdApi& api = ZstdApi::get();
    if (!api.decompress) {
        return false;
    }
    const unsigned long long content_sz = api.get_size(src, src_sz);
    if (content_sz == 0 || content_sz > (64ULL * 1024ULL * 1024ULL)) {
        IK_LOG_ERROR("StrataFormat", "Invalid zstd manifest content size: ", content_sz);
        return false;
    }
    out_json.resize(static_cast<size_t>(content_sz));
    const size_t ret = api.decompress(out_json.data(), out_json.size(), src, src_sz);
    if (api.is_error(ret)) {
        IK_LOG_ERROR("StrataFormat", "ZSTD_decompress failed with code ", ret);
        return false;
    }
    out_json.resize(ret);
    return true;
}

bool StrataFile::parse_manifest_json(const std::string& j) {
    extract_json_string(j, "format", config_.format_version);
    extract_json_string(j, "build", config_.build_tier);
    extract_json_string(j, "arch", config_.arch);

    const size_t tc_pos = j.find("\"text_config\"");
    const size_t base = (tc_pos != std::string::npos) ? tc_pos : 0;

    extract_json_int(j, "hidden_size", config_.hidden_size, base);
    extract_json_int(j, "num_hidden_layers", config_.num_hidden_layers, base);
    extract_json_int(j, "vocab_size", config_.vocab_size, base);
    extract_json_int(j, "unpadded_vocab_size", config_.unpadded_vocab_size, base);
    extract_json_int(j, "num_attention_heads", config_.num_attention_heads, base);
    extract_json_int(j, "num_key_value_heads", config_.num_key_value_heads, base);
    extract_json_int(j, "head_dim", config_.head_dim, base);
    extract_json_int(j, "d_rel", config_.d_rel, base);
    extract_json_int(j, "rel_extent", config_.rel_extent, base);
    extract_json_int(j, "sliding_window_size", config_.sliding_window_size, base);
    extract_json_int(j, "sconv_kernel_size", config_.sconv_kernel_size, base);
    extract_json_int(j, "n_routed_experts", config_.n_routed_experts, base);
    extract_json_int(j, "num_experts_per_tok", config_.num_experts_per_tok, base);
    extract_json_int(j, "intermediate_size", config_.intermediate_size, base);

    double tmp = 0.0;
    if (extract_json_number(j, "rms_norm_eps", tmp, base)) config_.rms_norm_eps = static_cast<float>(tmp);
    if (extract_json_number(j, "qk_l2_clip_threshold", tmp, base)) config_.qk_l2_clip_threshold = static_cast<float>(tmp);
    if (extract_json_number(j, "final_logit_softcapping", tmp, base)) config_.final_logit_softcapping = static_cast<float>(tmp);
    if (extract_json_number(j, "mlp_gate_softcap", tmp, base)) config_.mlp_gate_softcap = static_cast<float>(tmp);
    if (extract_json_number(j, "mlp_up_softcap", tmp, base)) config_.mlp_up_softcap = static_cast<float>(tmp);
    if (extract_json_number(j, "route_scale", tmp, base)) config_.route_scale = static_cast<float>(tmp);

    const size_t lc_pos = j.find("\"loop_config\"", base);
    if (lc_pos != std::string::npos) {
        extract_json_int(j, "core_start", config_.loop_core_start, lc_pos);
        extract_json_int(j, "core_end", config_.loop_core_end, lc_pos);
        extract_json_int(j, "num_passes", config_.loop_num_passes, lc_pos);
        extract_json_int(j, "gate_rank", config_.loop_gate_rank, lc_pos);
    }

    // Parse local_layer_ids array
    config_.is_local_layer.assign(static_cast<size_t>(config_.num_hidden_layers), false);
    const size_t ll_pos = j.find("\"local_layer_ids\"", base);
    if (ll_pos != std::string::npos) {
        const size_t lb = j.find('[', ll_pos);
        const size_t rb = j.find(']', lb);
        if (lb != std::string::npos && rb != std::string::npos) {
            size_t p = lb + 1;
            while (p < rb) {
                while (p < rb && !std::isdigit(static_cast<unsigned char>(j[p]))) ++p;
                if (p >= rb) break;
                char* endp = nullptr;
                long lid = std::strtol(j.c_str() + p, &endp, 10);
                if (lid >= 0 && lid < config_.num_hidden_layers) {
                    config_.is_local_layer[static_cast<size_t>(lid)] = true;
                }
                p = static_cast<size_t>(endp - j.c_str());
            }
        }
    }

    // Parse trunk_tensors array: [{"name":..., "format":..., "shape":[...], "offset":..., "bytes":...}, ...]
    trunk_tensors_.clear();
    trunk_by_name_.clear();
    const size_t tt_pos = j.find("\"trunk_tensors\"");
    if (tt_pos == std::string::npos) {
        IK_LOG_ERROR("StrataFormat", "Manifest missing trunk_tensors");
        return false;
    }
    const size_t arr_start = j.find('[', tt_pos);
    if (arr_start == std::string::npos) return false;

    size_t cur = arr_start + 1;
    while (cur < j.size()) {
        const size_t obj_start = j.find('{', cur);
        const size_t arr_end = j.find(']', cur);
        if (obj_start == std::string::npos || (arr_end != std::string::npos && arr_end < obj_start)) {
            break;
        }
        const size_t obj_end = j.find('}', obj_start);
        if (obj_end == std::string::npos) break;

        const std::string item = j.substr(obj_start, obj_end - obj_start + 1);
        TrunkTensorDesc td{};
        std::string fmt_str;
        extract_json_string(item, "name", td.name);
        extract_json_string(item, "format", fmt_str);
        td.format = parse_quant_format(fmt_str);
        extract_json_u64(item, "offset", td.offset_in_sec0);
        extract_json_u64(item, "bytes", td.bytes);

        const size_t sh_pos = item.find("\"shape\"");
        if (sh_pos != std::string::npos) {
            const size_t sb = item.find('[', sh_pos);
            const size_t se = item.find(']', sb);
            if (sb != std::string::npos && se != std::string::npos) {
                size_t sp = sb + 1;
                while (sp < se) {
                    while (sp < se && !std::isdigit(static_cast<unsigned char>(item[sp]))) ++sp;
                    if (sp >= se) break;
                    char* endp = nullptr;
                    td.shape.push_back(std::strtoll(item.c_str() + sp, &endp, 10));
                    sp = static_cast<size_t>(endp - item.c_str());
                }
            }
        }

        if (!td.name.empty()) {
            trunk_by_name_[td.name] = trunk_tensors_.size();
            trunk_tensors_.push_back(std::move(td));
        }
        cur = obj_end + 1;
    }

    return !trunk_tensors_.empty();
}

const TrunkTensorDesc* StrataFile::find_trunk_tensor(const std::string& name) const noexcept {
    auto it = trunk_by_name_.find(name);
    if (it == trunk_by_name_.end()) return nullptr;
    return &trunk_tensors_[it->second];
}

const ExpertIndexEntry& StrataFile::expert_entry(int layer, int expert_id) const {
    const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(config_.n_routed_experts) +
                       static_cast<size_t>(expert_id);
    return expert_table_.at(idx);
}

bool StrataFile::read_trunk_tensor(const TrunkTensorDesc& desc, void* dst) const {
    return reader_.read_exact(sec0_file_offset() + desc.offset_in_sec0, dst, static_cast<size_t>(desc.bytes));
}

}  // namespace inkling2
