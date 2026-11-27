#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling2 {

/// Lightweight BPE / UTF-8 Tokenizer for Inkling-2-Mini (`vocab_size = 201024`).
/// Loads a Hugging Face `tokenizer.json` vocab table when available, with deterministic
/// byte-level UTF-8 fallback so native generation works even standalone.
class InklingTokenizer {
public:
    bool load_tokenizer_json(const std::string& path);

    std::vector<int> encode(const std::string& text) const;
    std::string decode_token(int token_id) const;
    std::string decode(const std::vector<int>& tokens) const;

    bool has_vocab() const noexcept { return !id_to_piece_.empty(); }
    size_t vocab_size() const noexcept { return id_to_piece_.size(); }

private:
    std::unordered_map<std::string, int> piece_to_id_;
    std::vector<std::string> id_to_piece_;
};

}  // namespace inkling2
