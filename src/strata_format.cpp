#include "inkling2/strata_format.hpp"
#include "inkling2/logging.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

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

#ifdef _WIN32
using ZstdModule = HMODULE;
const char* const ZSTD_LIBRARY_NAMES[] = {
    "libzstd.dll", "zstd.dll", "C:\\Program Files\\Git\\ucrt64\\bin\\libzstd.dll",
    "C:\\Program Files\\Git\\mingw64\\bin\\libzstd.dll",
};
ZstdModule open_zstd(const char* path) { return LoadLibraryA(path); }
void close_zstd(ZstdModule module) { FreeLibrary(module); }
FARPROC zstd_symbol(ZstdModule module, const char* name) { return GetProcAddress(module, name); }
#else
using ZstdModule = void*;
const char* const ZSTD_LIBRARY_NAMES[] = {"libzstd.so.1"};
ZstdModule open_zstd(const char* path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
void close_zstd(ZstdModule module) { dlclose(module); }
void* zstd_symbol(ZstdModule module, const char* name) { return dlsym(module, name); }
#endif

struct ZstdApi {
    ZstdModule mod = nullptr;
    ZstdGetFrameContentSizeFn get_size = nullptr;
    ZstdDecompressFn decompress = nullptr;
    ZstdIsErrorFn is_error = nullptr;

    static const ZstdApi& get() {
        static ZstdApi api = load();
        return api;
    }

    static ZstdApi load() {
        ZstdApi api{};
        for (const char* path : ZSTD_LIBRARY_NAMES) {
            const auto h = open_zstd(path);
            if (h != nullptr) {
                auto gs = reinterpret_cast<ZstdGetFrameContentSizeFn>(
                    zstd_symbol(h, "ZSTD_getFrameContentSize"));
                auto dc = reinterpret_cast<ZstdDecompressFn>(
                    zstd_symbol(h, "ZSTD_decompress"));
                auto ie = reinterpret_cast<ZstdIsErrorFn>(
                    zstd_symbol(h, "ZSTD_isError"));
                if (gs && dc && ie) {
                    api.mod = h;
                    api.get_size = gs;
                    api.decompress = dc;
                    api.is_error = ie;
                    IK_LOG_INFO("StrataFormat", "Loaded zstd runtime from ", path);
                    return api;
                }
                close_zstd(h);
            }
        }
        IK_LOG_ERROR("StrataFormat", "Failed to load the zstd runtime for .strata manifest decoding");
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
        case QuantFormat::MX8:    return "MX8";
        case QuantFormat::S5_K:   return "S5_K";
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
    if (s == "S5_K") return QuantFormat::S5_K;
    if (s == "MX8") return QuantFormat::MX8;
    if (s == "S4_K")   return QuantFormat::S4_K;
    if (s == "S8_0")   return QuantFormat::S8_0;
    return QuantFormat::Unknown;
}

QuantFormat expert_code_to_format(uint8_t code) noexcept {
    switch (code) {
        case 2:  return QuantFormat::S2_K;
        case 3:  return QuantFormat::S3_K;
        case 16: return QuantFormat::MX8;
        case 5:  return QuantFormat::S5_K;
        case 4:  return QuantFormat::S4_K;
        case 6:  return QuantFormat::S6_K;
        case 8:  return QuantFormat::S8_0;
        case 15: return QuantFormat::SF4;
        default: return QuantFormat::Unknown;
    }
}

namespace {

constexpr size_t kStrataNumSections = 6;
constexpr size_t kStrataSectionDescBytes = 64;
constexpr size_t kStrataTableOffset4K = 0x10;
constexpr size_t kStrataTableOffset16K = 0x20;
constexpr uint64_t kStrataPage4K = 4096;
constexpr uint64_t kStrataPage16K = 16384;
constexpr size_t kStrataHeaderNeed = kStrataTableOffset16K + kStrataNumSections * kStrataSectionDescBytes + 32;

struct HeaderProbe {
    std::array<StrataSectionDesc, kStrataNumSections> sections{};
    bool aligned = true;
    bool ids = true;
    bool ranges = true;
    bool any_section = false;
    std::string why;

    bool strict() const noexcept { return aligned && ids && ranges && any_section; }
};

HeaderProbe probe_section_table(const uint8_t* frame, size_t table_off, uint64_t page, uint64_t file_size) {
    HeaderProbe probe{};
    auto fail = [&](bool& flag, const std::string& msg) {
        flag = false;
        if (probe.why.empty()) probe.why = msg;
    };

    for (size_t i = 0; i < kStrataNumSections; ++i) {
        const uint8_t* p = frame + table_off + i * kStrataSectionDescBytes;
        auto& section = probe.sections[i];
        section.offset = read_le<uint64_t>(p);
        section.size = read_le<uint64_t>(p + 8);
        std::memcpy(section.sha256.data(), p + 16, 32);
        section.id = read_le<uint32_t>(p + 48);
        section.flags = read_le<uint32_t>(p + 52);

        if (section.id != i) {
            fail(probe.ids, "entry " + std::to_string(i) + " has section_id " + std::to_string(section.id));
        }
        if (file_size != 0 && section.offset > file_size) {
            fail(probe.ranges, "Section offset is past EOF");
        }
        if (section.size == 0) continue;
        probe.any_section = true;
        if (section.offset % page != 0) {
            fail(probe.aligned, "Section " + std::to_string(i) + " is not " + std::to_string(page / 1024) +
                                    " KiB aligned (offset " + std::to_string(section.offset) + ")");
        }
        if (section.offset < kStrataPage4K || section.offset + section.size < section.offset) {
            fail(probe.ranges, "Section " + std::to_string(i) + " has an invalid offset " + std::to_string(section.offset));
        } else if (file_size != 0 && (section.offset > file_size || section.size > file_size - section.offset)) {
            fail(probe.ranges, "Section " + std::to_string(i) + " ends past EOF");
        }
    }

    if (probe.ranges) {
        std::array<const StrataSectionDesc*, kStrataNumSections> active{};
        size_t active_n = 0;
        for (size_t i = 0; i < kStrataNumSections; ++i) {
            if (probe.sections[i].size != 0) active[active_n++] = &probe.sections[i];
        }
        std::sort(active.begin(), active.begin() + static_cast<ptrdiff_t>(active_n),
                  [](const StrataSectionDesc* a, const StrataSectionDesc* b) { return a->offset < b->offset; });
        for (size_t k = 1; k < active_n; ++k) {
            if (active[k]->offset < active[k - 1]->offset + active[k - 1]->size) {
                fail(probe.ranges, "Sections " + std::to_string(active[k - 1]->id) + " and " +
                                       std::to_string(active[k]->id) + " overlap");
                break;
            }
        }
    }
    return probe;
}

}  // namespace

bool parse_strata_header_frame(const uint8_t* frame,
                               size_t frame_len,
                               uint64_t file_size,
                               StrataHeaderInfo& out,
                               std::string& err) {
    if (frame == nullptr || frame_len < kStrataHeaderNeed) {
        err = "Short .strata header frame";
        return false;
    }
    if (std::memcmp(frame, "STRATA\0\1", 8) != 0) {
        err = "Invalid .strata magic bytes";
        return false;
    }

    StrataHeaderInfo h{};
    h.format_version = read_le<uint16_t>(frame + 8);
    if (h.format_version != 1) {
        err = "Unsupported .strata format version";
        return false;
    }
    h.profile = read_le<uint16_t>(frame + 12);
    h.num_sections = read_le<uint16_t>(frame + 14);
    if (h.num_sections != kStrataNumSections) {
        err = "Unexpected section count: " + std::to_string(h.num_sections);
        return false;
    }

    const HeaderProbe p4k = probe_section_table(frame, kStrataTableOffset4K, kStrataPage4K, file_size);
    const HeaderProbe p16k = probe_section_table(frame, kStrataTableOffset16K, kStrataPage16K, file_size);
    if (p4k.strict() && p16k.strict()) {
        err = "Ambiguous .strata header: valid as both 4 KiB (0x10) and 16 KiB (0x20) layouts";
        return false;
    }

    const HeaderProbe* pick = nullptr;
    if (p16k.strict()) {
        pick = &p16k;
        h.layout = StrataLayout::Page16K;
        h.page_size = static_cast<uint32_t>(kStrataPage16K);
        h.section_table_offset = static_cast<uint32_t>(kStrataTableOffset16K);
        h.tile_layout_id = read_le<uint16_t>(frame + 0x10);
        if (h.tile_layout_id != 0) {
            err = "Unsupported SQv2 tile layout";
            return false;
        }
    } else if (p4k.strict()) {
        pick = &p4k;
        h.layout = StrataLayout::Page4K;
        h.page_size = static_cast<uint32_t>(kStrataPage4K);
        h.section_table_offset = static_cast<uint32_t>(kStrataTableOffset4K);
        h.tile_layout_id = 0;
    } else {
        err = "Invalid .strata header: neither 4 KiB (" +
              (p4k.why.empty() ? std::string("no non-empty sections") : p4k.why) +
              ") nor 16 KiB (" +
              (p16k.why.empty() ? std::string("no non-empty sections") : p16k.why) + ")";
        return false;
    }

    h.sections = pick->sections;
    out = h;
    return true;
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

    std::string header_err;
    if (!parse_strata_header_frame(hdr.data(), hdr.size(), reader_.file_size(), header_info_, header_err)) {
        IK_LOG_ERROR("StrataFormat", "Header parse failed for ", path, ": ", header_err);
        return false;
    }

    sections_.assign(header_info_.sections.begin(), header_info_.sections.end());

    IK_LOG_INFO("StrataFormat",
                "Opened ", path, " (size=", (reader_.file_size() / (1024.0 * 1024.0 * 1024.0)),
                " GiB, fmt=", header_info_.format_version,
                ", layout=", (header_info_.layout == StrataLayout::Page16K ? "16KiB" : "4KiB"),
                ", tile_layout_id=", header_info_.tile_layout_id,
                ", sections=", header_info_.num_sections, ")");

    // Read and decompress manifest
    const auto& manifest = sections_.front();
    if (manifest.size == 0 || manifest.size > 64ULL * 1024 * 1024 || sections_[1].size == 0) {
        IK_LOG_ERROR("StrataFormat", "Invalid manifest or empty trunk section");
        return false;
    }
    std::vector<uint8_t> comp_manifest(static_cast<size_t>(manifest.size));
    if (!reader_.read_exact(manifest.offset, comp_manifest.data(), comp_manifest.size())) {
        IK_LOG_ERROR("StrataFormat", "Failed to read compressed manifest at offset ", manifest.offset);
        return false;
    }

    if (verify_manifest_sha256) {
        uint8_t actual_sha[32]{};
        if (!OsRuntime::sha256_bytes(comp_manifest.data(), comp_manifest.size(), actual_sha) ||
            std::memcmp(actual_sha, manifest.sha256.data(), 32) != 0) {
            IK_LOG_ERROR("StrataFormat", "Manifest SHA-256 verification failed");
            return false;
        }
        IK_LOG_INFO("StrataFormat", "Manifest SHA-256 verified OK (", OsRuntime::bytes_to_hex(actual_sha, 8), "...)");
    }

    std::string manifest_json;
    if (!decompress_zstd(comp_manifest.data(), comp_manifest.size(), manifest_json)) {
        return false;
    }
    if (!parse_manifest_json(manifest_json)) {
        return false;
    }

    // Each layer's directory is physically ordered independently of the router's expert IDs.
    const auto& directory = sections_[3];
    const bool has_load_order = (directory.flags & 1u) != 0;
    if (config_.num_hidden_layers <= 0 || config_.n_routed_experts <= 0) return false;
    const size_t total_experts =
        static_cast<size_t>(config_.num_hidden_layers) * static_cast<size_t>(config_.n_routed_experts);
    const size_t idx_bytes = total_experts * 32ULL;
    const size_t exact_dir_bytes = idx_bytes + (has_load_order ? total_experts * 2 : 0);
    const size_t page = header_info_.page_size;
    const bool dir_size_ok = directory.size == exact_dir_bytes ||
        (header_info_.layout == StrataLayout::Page16K &&
         directory.size == ((exact_dir_bytes + page - 1) / page) * page);
    if (total_experts > 65536 || !dir_size_ok) {
        IK_LOG_ERROR("StrataFormat", "Invalid expert directory length: ", directory.size,
                     " (expected ", exact_dir_bytes, ", page_size=", header_info_.page_size, ")");
        return false;
    }
    std::vector<uint8_t> raw_idx(static_cast<size_t>(directory.size));
    if (!reader_.read_exact(directory.offset, raw_idx.data(), raw_idx.size())) {
        IK_LOG_ERROR("StrataFormat", "Failed to read expert directory");
        return false;
    }

    expert_table_.assign(total_experts, {});
    const size_t per_layer = static_cast<size_t>(config_.n_routed_experts);
    size_t cnt_sf4 = 0, cnt_s3k = 0, cnt_s2k = 0, cnt_other = 0;
    for (size_t rank = 0; rank < total_experts; ++rank) {
        const size_t slot = has_load_order ? read_le<uint16_t>(raw_idx.data() + idx_bytes + rank * 2) : rank;
        if (slot >= total_experts) {
            IK_LOG_ERROR("StrataFormat", "Invalid load-order slot ", slot);
            return false;
        }
        const uint8_t* e = raw_idx.data() + slot * 32;
        const size_t id = read_le<uint16_t>(e);
        if (id >= per_layer) {
            IK_LOG_ERROR("StrataFormat", "Invalid routed expert ID ", id, " in directory slot ", slot);
            return false;
        }
        ExpertIndexEntry& dst = expert_table_[slot / per_layer * per_layer + id];
        if (dst.total_bytes != 0) {
            IK_LOG_ERROR("StrataFormat", "Duplicate expert in directory or load order at slot ", slot);
            return false;
        }
        dst.priority_rank = static_cast<uint16_t>(rank);
        dst.gu_format = expert_code_to_format(e[2]);
        dst.d_format = expert_code_to_format(e[3]);
        dst.offset_in_sec3 = read_le<uint64_t>(e + 8);
        dst.total_bytes = read_le<uint32_t>(e + 16);
        dst.gu_bytes = read_le<uint32_t>(e + 20);
        if (dst.gu_bytes == 0 || dst.gu_bytes >= dst.total_bytes ||
            dst.offset_in_sec3 > sec3_size() || dst.total_bytes > sec3_size() - dst.offset_in_sec3) {
            IK_LOG_ERROR("StrataFormat", "Invalid expert body at directory slot ", slot);
            return false;
        }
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
    extract_json_int(j, "model_max_length", config_.model_max_length, base);
    extract_json_int(j, "sconv_kernel_size", config_.sconv_kernel_size, base);
    extract_json_int(j, "n_layers_per_attn_res_block", config_.n_layers_per_attn_res_block, base);
    extract_json_int(j, "n_routed_experts", config_.n_routed_experts, base);
    extract_json_int(j, "num_experts_per_tok", config_.num_experts_per_tok, base);
    extract_json_int(j, "intermediate_size", config_.intermediate_size, base);

    double tmp = 0.0;
    if (extract_json_number(j, "rms_norm_eps", tmp, base)) config_.rms_norm_eps = static_cast<float>(tmp);
    if (extract_json_number(j, "qk_l2_clip_threshold", tmp, base)) config_.qk_l2_clip_threshold = static_cast<float>(tmp);
    if (extract_json_number(j, "rel_l2_clip_threshold", tmp, base)) config_.rel_l2_clip_threshold = static_cast<float>(tmp);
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
