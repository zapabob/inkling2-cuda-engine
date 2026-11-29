#include "inkling2/engine.hpp"
#include "inkling2/logging.hpp"
#include "inkling2/tokenizer.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int kDefaultOutput = 512;
constexpr int kMaxOutput = 1024;

void log_usage() {
    IK_LOG_INFO("CLI", "Usage: inkling2-engine <command> [options]");
    IK_LOG_INFO("CLI", "  --version                                  Print the runtime version");
    IK_LOG_INFO("CLI", "  bench-replay <path.strata> <csv-token-ids> Measure identical inputs for kernel comparisons");
    IK_LOG_INFO("CLI", "  bench-tc                                   Run CUDA 13.5 sm_120a Tensor Core benchmark (BF16/INT8/NVFP4)");
    IK_LOG_INFO("CLI", "  inspect <path.strata>                      Inspect .strata v1.1 header, manifest, and expert distribution");
    IK_LOG_INFO("CLI", "  bench <path.strata> [tokens=16]            Load SC117 model with 3-Tier Cache and benchmark 48-layer looped decode");
    IK_LOG_INFO("CLI", "  generate <path.strata> <prompt> [max=512]  Run native generation (maximum 1024 tokens)");
    IK_LOG_INFO("CLI", "  generate-token-ids <path.strata>           Generate from token IDs received on stdin");
    IK_LOG_INFO("CLI", "  serve-token-ids <path.strata>              Serve independent token requests with resident weights");
}

bool parse_nonnegative(std::string_view s, int& result) {
    if (s.empty()) return false;
    const auto end = s.data() + s.size();
    const auto parsed = std::from_chars(s.data(), end, result);
    return parsed.ec == std::errc{} && parsed.ptr == end && result >= 0;
}

bool parse_token_ids(std::string_view text, size_t limit, std::vector<int>& ids) {
    for (;;) {
        const auto comma = text.find(',');
        int id;
        if (ids.size() >= limit || !parse_nonnegative(text.substr(0, comma), id)) return false;
        ids.push_back(id);
        if (comma == std::string_view::npos) return true;
        text.remove_prefix(comma + 1);
    }
}

using ChannelPrefixes = std::vector<std::vector<int>>;

bool parse_channels(std::string_view field, ChannelPrefixes& prefixes) {
    for (;;) {
        const auto sep = field.find(';');
        std::vector<int> ids;
        if (prefixes.size() >= 129 || !parse_token_ids(field.substr(0, sep), 65, ids)) return false;
        for (const auto& other : prefixes) {
            const auto common = std::min(ids.size(), other.size());
            if (std::equal(ids.begin(), ids.begin() + common, other.begin())) return false;
        }
        prefixes.push_back(std::move(ids));
        if (sep == std::string_view::npos) return true;
        field.remove_prefix(sep + 1);
    }
}

bool select_channel_token(inkling2::Inkling2Engine& engine, ChannelPrefixes& remaining, size_t index, int& next) {
    if (remaining.empty()) return true;
    std::vector<int> allowed;
    for (const auto& prefix : remaining) {
        const int id = prefix[index];
        if (std::find(allowed.begin(), allowed.end(), id) == allowed.end()) allowed.push_back(id);
    }
    if (!engine.select_allowed_token(allowed, next)) return false;
    remaining.erase(std::remove_if(remaining.begin(), remaining.end(),
        [index, next](const auto& prefix) { return prefix[index] != next; }), remaining.end());
    if (remaining.front().size() == index + 1) remaining.clear();
    return true;
}

int generate_request(inkling2::Inkling2Engine& engine, const inkling2::EngineOptions& opts,
                     bool& loaded, bool reuse, std::string_view fields) {
    const auto first = fields.find('\t');
    int max_new;
    if (first == std::string_view::npos || !parse_nonnegative(fields.substr(0, first), max_new)
        || max_new < 1 || max_new > kMaxOutput || max_new >= opts.max_seq_len) return 1;
    fields.remove_prefix(first + 1);
    const auto second = fields.find('\t');
    std::vector<int> stop_ids, input_ids;
    if (second == std::string_view::npos || !parse_token_ids(fields.substr(0, second), 8, stop_ids)) return 1;
    fields.remove_prefix(second + 1);
    const auto channels = fields.find('\t');
    ChannelPrefixes prefixes;
    if (!parse_token_ids(fields.substr(0, channels), static_cast<size_t>(opts.max_seq_len - max_new), input_ids)
        || (channels != std::string_view::npos && !parse_channels(fields.substr(channels + 1), prefixes))) return 1;

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (!loaded) {
        if (!engine.load(opts)) return 2;
        loaded = true;
    }
    const int vocab_size = engine.file().config().unpadded_vocab_size;
    const auto out_of_range = [vocab_size](int id) { return id < 0 || id >= vocab_size; };
    if (std::any_of(input_ids.begin(), input_ids.end(), out_of_range)
        || std::any_of(stop_ids.begin(), stop_ids.end(), out_of_range)) return 1;
    for (const auto& prefix : prefixes) {
        if (std::any_of(prefix.begin(), prefix.end(), [&](int id) {
            return out_of_range(id) || std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end();
        })) return 1;
    }

    int pos = static_cast<int>(input_ids.size()), next = -1;
    size_t reused = 0;
    const auto before = engine.expert_stats();
    const auto projection_before = engine.projection_stats();
    const auto prefill_start = Clock::now();
    if (!engine.prefill(input_ids, max_new, reuse, next, reused)) return 3;
    const auto decode_start = Clock::now();
    std::vector<int> generated;
    for (int i = 0; i < max_new; ++i) {
        if (!select_channel_token(engine, prefixes, generated.size(), next) || out_of_range(next)) return 3;
        if (std::find(stop_ids.begin(), stop_ids.end(), next) != stop_ids.end()) break;
        generated.push_back(next);
        if (i + 1 < max_new && !engine.forward_step(next, pos++, &next)) return 3;
    }
    const auto end = Clock::now();
    const auto seconds = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
    const auto after = engine.expert_stats();
    const auto projection_after = engine.projection_stats();
    IK_LOG_INFO("RequestTiming", "setup_s=", seconds(prefill_start-start),
                " input=", input_ids.size(), " reused_prefix=", reused, " prefill_s=", seconds(decode_start-prefill_start),
                " output=", generated.size(), " decode_s=", seconds(end-decode_start),
                " origin_bytes=", after.nvme_bytes_read-before.nvme_bytes_read,
                " origin_wait_s=", static_cast<double>(after.origin_wait_ns-before.origin_wait_ns)*1e-9,
                " resident_fills=", after.resident_fills-before.resident_fills,
                " vram_hits=", after.vram_hits-before.vram_hits,
                " ram_hits=", after.ram_dma_hits-before.ram_dma_hits,
                " origin_hits=", after.nvme_hits-before.nvme_hits,
                " scratch_nvme_hits=", after.scratch_hits[0]-before.scratch_hits[0],
                " scratch_sata_hits=", after.scratch_hits[1]-before.scratch_hits[1],
                " scratch_usb_hits=", after.scratch_hits[2]-before.scratch_hits[2],
                " graph_builds=", projection_after.graph_builds-projection_before.graph_builds,
                " graph_launches=", projection_after.graph_launches-projection_before.graph_launches,
                " q8_mma_launches=", projection_after.q8_mma_launches-projection_before.q8_mma_launches,
                " bf16_mma_launches=", projection_after.bf16_mma_launches-projection_before.bf16_mma_launches);
    std::cout << (generated.size() == static_cast<size_t>(max_new) ? "length" : "stop") << '\t';
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i != 0) std::cout << ',';
        std::cout << generated[i];
    }
    std::cout << std::endl;
    return std::cout ? 0 : 4;
}

bool handle_adapter_command(inkling2::Inkling2Engine& engine, bool loaded, std::string_view cmd) {
    std::string err;
    const uint32_t expected_dim = loaded ? static_cast<uint32_t>(engine.file().config().hidden_size) : 0u;
    if (cmd == "status") {
        const auto st = engine.lora_adapter().adapter_status();
        std::cout << "adapter\tstatus\tloaded=" << (st.loaded ? 1 : 0)
                  << ",active=" << (st.active ? 1 : 0)
                  << ",device_ready=" << (st.device_ready ? 1 : 0)
                  << ",rank=" << st.rank
                  << ",hidden_dim=" << st.hidden_dim
                  << ",steps=" << st.evolution_steps << std::endl;
        return true;
    }
    if (cmd.starts_with("load\t")) {
        const std::string path(cmd.substr(5));
        if (engine.lora_adapter().load_adapter(path, err)) {
            std::cout << "adapter\tok\tloaded" << std::endl;
        } else {
            std::cout << "adapter\terr\t" << err << std::endl;
        }
        return true;
    }
    if (cmd == "activate") {
        if (!loaded) {
            std::cout << "adapter\terr\tload the base model before activation" << std::endl;
            return true;
        }
        if (engine.lora_adapter().activate_adapter(expected_dim, err)) {
            std::cout << "adapter\tok\tactive" << std::endl;
        } else {
            std::cout << "adapter\terr\t" << err << std::endl;
        }
        return true;
    }
    if (cmd == "deactivate") {
        engine.lora_adapter().deactivate_adapter();
        std::cout << "adapter\tok\tinactive" << std::endl;
        return true;
    }
    if (cmd == "rollback") {
        if (!loaded) {
            std::cout << "adapter\terr\tload the base model before rollback" << std::endl;
            return true;
        }
        if (engine.lora_adapter().rollback_adapter(err)) {
            std::cout << "adapter\tok\trolled_back" << std::endl;
        } else {
            std::cout << "adapter\terr\t" << err << std::endl;
        }
        return true;
    }
    std::cout << "adapter\terr\tunknown adapter command" << std::endl;
    return true;
}

int generate_from_token_ids(const char* path, bool resident, int context) {
    inkling2::EngineOptions opts{};
    opts.strata_path = path;
    opts.max_seq_len = context;
    inkling2::Inkling2Engine engine;
    const char* setting = std::getenv("INKLING2_PROMPT_PREFIX_CACHE");
    if (!setting) setting = std::getenv("INKLING2_LOCAL_CONSOLE");
    const bool reuse = resident && setting && std::string_view(setting) == "1";
    bool loaded = false;
    do {
        std::string line;
        for (int c; (c = std::cin.get()) != '\n';) {
            if (c == EOF) return resident && line.empty() && std::cin.eof() ? 0 : 1;
            // Up to six decimal digits and a comma per vocabulary ID, plus the header.
            if (line.size() >= static_cast<size_t>(context) * 7 + 65536) return 1;
            line.push_back(static_cast<char>(c));
        }
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (resident && line == "warmup") {
            if (!loaded && !engine.load(opts)) {
                std::cout << "error\t2" << std::endl;
                return 2;
            }
            loaded = true;
            std::cout << "ready" << std::endl;
            continue;
        }
        if (resident && std::string_view(line).starts_with("adapter\t")) {
            if (line != "adapter\tstatus") engine.forget_prompt();
            handle_adapter_command(engine, loaded, std::string_view(line).substr(8));
            continue;
        }
        const int status = generate_request(engine, opts, loaded, reuse, line);
        if (status != 0) {
            if (resident) std::cout << "error\t" << status << std::endl;
            return status;
        }
    } while (resident);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        log_usage();
        return 1;
    }

    const std::string cmd = argv[1];
    if (cmd == "--version" && argc == 2) {
        std::cout << INKLING2_VERSION << '\n';
        return 0;
    }

    if ((cmd == "generate-token-ids" || cmd == "serve-token-ids") && (argc == 3 || argc == 5)) {
        int context = inkling2::EngineOptions{}.max_seq_len;
        if (argc == 5 && (std::string_view(argv[3]) != "--context" ||
            !parse_nonnegative(argv[4], context) || context < 1 || context > inkling2::EngineOptions::max_supported_context)) return 1;
        return generate_from_token_ids(argv[2], cmd == "serve-token-ids", context);
    }

    if (cmd == "bench-tc") {
        inkling2::OsRuntime os;
        if (!os.initialize()) return 2;
        const auto res = inkling2::Inkling2Engine::benchmark_tensor_cores(1024, 2304, 2304, 50);
        IK_LOG_INFO("BenchTC",
                    "CUDA 13.5 sm_120a Tensor Core Results (M=1024, N=2304, K=2304): ",
                    "BF16=", res.bf16_tflops, " TFLOPS | ",
                    "INT8=", res.int8_tops, " TOPS | ",
                    "NVFP4=", res.nvfp4_tflops, " TFLOPS");
        return 0;
    }

    if (cmd == "inspect" && argc >= 3) {
        inkling2::OsRuntime os;
        os.initialize();
        inkling2::StrataFile sf;
        if (!sf.open(argv[2], true)) {
            return 2;
        }
        const auto& cfg = sf.config();
        IK_LOG_INFO("Inspect",
                    "Model=", cfg.build_tier, " arch=", cfg.arch,
                    " H=", cfg.hidden_size, " L=", cfg.num_hidden_layers,
                    " E=", cfg.n_routed_experts, " TopK=", cfg.num_experts_per_tok,
                    " FF=", cfg.intermediate_size, " V=", cfg.vocab_size,
                    " Loop=", cfg.loop_core_start, "..", cfg.loop_core_end - 1,
                    "x", cfg.loop_num_passes);
        return 0;
    }

    if ((cmd == "bench" || cmd == "bench-replay") && argc >= 3) {
        inkling2::EngineOptions opts{};
        opts.strata_path = argv[2];
        std::vector<int> replay;
        if (cmd == "bench-replay" && (argc != 4 || !parse_token_ids(argv[3], 4095, replay))) return 1;
        const int n_tokens = replay.empty() ? ((argc >= 4) ? std::atoi(argv[3]) : 16) : static_cast<int>(replay.size());

        inkling2::Inkling2Engine engine;
        if (!engine.load(opts)) {
            return 2;
        }
        inkling2::DecodeBenchmarkResult res{};
        if (!engine.benchmark_decode(n_tokens, res, replay)) {
            IK_LOG_ERROR("Bench", "Decode benchmark failed");
            return 3;
        }
        std::string token_ids;
        for (int id : res.sampled_tokens) {
            if (!token_ids.empty()) token_ids += ',';
            token_ids += std::to_string(id);
        }
        IK_LOG_INFO("Bench", "Sampled token IDs: ", token_ids);
        IK_LOG_INFO("Bench",
                    "SC117 ", engine.file().config().build_tier,
                    " 48-logical-layer decode: ",
                    res.tokens_generated, " tokens in ", res.total_ms, " ms (",
                    res.ms_per_token, " ms/tok, ", res.tokens_per_sec, " tok/s) | ",
                    "Cache hits: VRAM=", res.cache_stats.vram_hits,
                    " PinnedRAM_DMA=", res.cache_stats.ram_dma_hits,
                    " Origin=", res.cache_stats.nvme_hits, " Scratch NVMe/SATA/USB=", res.cache_stats.scratch_hits[0],
                    "/", res.cache_stats.scratch_hits[1], "/", res.cache_stats.scratch_hits[2]);
        return 0;
    }

    if (cmd == "daemon" && argc >= 3) {
        // Persistent VRAM-resident generation daemon (reads "<max_tokens>\t<prompt>\n" on stdin, writes text line on stdout)
        inkling2::EngineOptions opts{};
        opts.strata_path = argv[2];

        inkling2::InklingTokenizer tok;
        const std::filesystem::path model_dir = std::filesystem::path(opts.strata_path).parent_path();
        const std::filesystem::path tok_path = model_dir / "tokenizer.json";
        if (std::filesystem::exists(tok_path)) {
            tok.load_tokenizer_json(tok_path.string());
        }

        inkling2::Inkling2Engine engine;
        if (!engine.load(opts)) {
            return 2;
        }
        std::fputs("READY\n", stdout);
        std::fflush(stdout);

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line == "__QUIT__") break;
            int max_new = kDefaultOutput;
            std::string prompt = line;
            const size_t tab = line.find('\t');
            if (tab != std::string::npos) {
                max_new = std::clamp(std::atoi(line.substr(0, tab).c_str()), 1, kMaxOutput);
                prompt = line.substr(tab + 1);
            }
            std::vector<int> prompt_ids = tok.encode(prompt);
            if (prompt_ids.empty()) prompt_ids.push_back(1);
            int pos = 0;
            int next_tok = 1;
            bool ok = true;
            for (int id : prompt_ids) {
                if (!engine.forward_step(id, pos++, &next_tok)) { ok = false; break; }
            }
            std::vector<int> generated;
            if (ok) {
                generated.push_back(next_tok);
                for (int i = 1; i < max_new; ++i) {
                    if (!engine.forward_step(next_tok, pos++, &next_tok)) break;
                    generated.push_back(next_tok);
                }
            }
            std::string text = tok.decode(generated);
            for (char& c : text) {
                if (c == '\n' || c == '\r') c = ' ';
            }
            std::fwrite(text.data(), 1, text.size(), stdout);
            std::fputc('\n', stdout);
            std::fflush(stdout);
        }
        return 0;
    }

    if (cmd == "generate" && argc >= 4) {
        inkling2::EngineOptions opts{};
        opts.strata_path = argv[2];
        const std::string prompt = argv[3];
        int max_new = kDefaultOutput;
        if (argc >= 5 && (!parse_nonnegative(argv[4], max_new) || max_new < 1 || max_new > kMaxOutput)) return 1;

        inkling2::InklingTokenizer tok;
        const std::filesystem::path model_dir = std::filesystem::path(opts.strata_path).parent_path();
        const std::filesystem::path tok_path = model_dir / "tokenizer.json";
        if (std::filesystem::exists(tok_path)) {
            tok.load_tokenizer_json(tok_path.string());
        }

        inkling2::Inkling2Engine engine;
        if (!engine.load(opts)) {
            return 2;
        }
        std::vector<int> prompt_ids = tok.encode(prompt);
        if (prompt_ids.empty()) prompt_ids.push_back(1);

        int pos = 0;
        int next_tok = 1;
        for (int id : prompt_ids) {
            if (!engine.forward_step(id, pos++, &next_tok)) return 3;
        }
        std::vector<int> generated;
        generated.push_back(next_tok);
        for (int i = 1; i < max_new; ++i) {
            if (!engine.forward_step(next_tok, pos++, &next_tok)) return 3;
            generated.push_back(next_tok);
        }
        const std::string text = tok.decode(generated);
        std::fwrite(text.data(), 1, text.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
        return 0;
    }

    log_usage();
    return 1;
}
