#include "inkling2/engine.hpp"
#include "inkling2/logging.hpp"
#include "inkling2/tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

void log_usage() {
    IK_LOG_INFO("CLI", "Usage: inkling2-engine <command> [options]");
    IK_LOG_INFO("CLI", "  bench-tc                                   Run CUDA 13.5 sm_120a Tensor Core benchmark (BF16/INT8/NVFP4)");
    IK_LOG_INFO("CLI", "  inspect <path.strata>                      Inspect .strata v1.1 header, manifest, and expert distribution");
    IK_LOG_INFO("CLI", "  bench <path.strata> [tokens=16]            Load SC117 model with 3-Tier Cache and benchmark 48-layer looped decode");
    IK_LOG_INFO("CLI", "  generate <path.strata> <prompt> [max=16]   Run BPE tokenized 48-layer native generation (writes text to stdout)");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        log_usage();
        return 1;
    }

    const std::string cmd = argv[1];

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

    if (cmd == "bench" && argc >= 3) {
        inkling2::EngineOptions opts{};
        opts.strata_path = argv[2];
        const int n_tokens = (argc >= 4) ? std::atoi(argv[3]) : 16;

        inkling2::Inkling2Engine engine;
        if (!engine.load(opts)) {
            return 2;
        }
        inkling2::DecodeBenchmarkResult res{};
        if (!engine.benchmark_decode(n_tokens, res)) {
            IK_LOG_ERROR("Bench", "Decode benchmark failed");
            return 3;
        }
        IK_LOG_INFO("Bench",
                    "SC117 ", engine.file().config().build_tier,
                    " 48-logical-layer decode: ",
                    res.tokens_generated, " tokens in ", res.total_ms, " ms (",
                    res.ms_per_token, " ms/tok, ", res.tokens_per_sec, " tok/s) | ",
                    "Cache hits: VRAM=", res.cache_stats.vram_hits,
                    " PinnedRAM_DMA=", res.cache_stats.ram_dma_hits,
                    " DirectNVMe=", res.cache_stats.nvme_hits);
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
            int max_new = 16;
            std::string prompt = line;
            const size_t tab = line.find('\t');
            if (tab != std::string::npos) {
                max_new = std::max(1, std::min(128, std::atoi(line.substr(0, tab).c_str())));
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
        const int max_new = (argc >= 5) ? std::max(1, std::atoi(argv[4])) : 16;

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
