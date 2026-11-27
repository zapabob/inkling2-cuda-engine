#include "inkling2/tokenizer.hpp"
#include "inkling2/logging.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace inkling2 {

bool InklingTokenizer::load_tokenizer_json(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string s = oss.str();

    const size_t vocab_pos = s.find("\"vocab\"");
    if (vocab_pos == std::string::npos) return false;
    const size_t lb = s.find('{', vocab_pos);
    if (lb == std::string::npos) return false;

    piece_to_id_.clear();
    id_to_piece_.clear();

    size_t cur = lb + 1;
    int max_id = -1;
    std::vector<std::pair<std::string, int>> pairs;
    pairs.reserve(201024);

    while (cur < s.size()) {
        while (cur < s.size() && (s[cur] == ' ' || s[cur] == '\n' || s[cur] == '\r' || s[cur] == '\t' || s[cur] == ',')) {
            ++cur;
        }
        if (cur >= s.size() || s[cur] == '}') break;
        if (s[cur] != '"') break;
        ++cur;
        std::string key;
        while (cur < s.size() && s[cur] != '"') {
            if (s[cur] == '\\' && cur + 1 < s.size()) {
                char nxt = s[cur + 1];
                if (nxt == 'n') key.push_back('\n');
                else if (nxt == 't') key.push_back('\t');
                else key.push_back(nxt);
                cur += 2;
            } else {
                key.push_back(s[cur++]);
            }
        }
        if (cur >= s.size()) break;
        ++cur;  // skip closing quote
        const size_t colon = s.find(':', cur);
        if (colon == std::string::npos) break;
        cur = colon + 1;
        while (cur < s.size() && (s[cur] == ' ' || s[cur] == '\t')) ++cur;
        char* endp = nullptr;
        const long id = std::strtol(s.c_str() + cur, &endp, 10);
        if (endp == s.c_str() + cur) break;
        cur = static_cast<size_t>(endp - s.c_str());
        if (id >= 0 && id < 262144) {
            max_id = std::max(max_id, static_cast<int>(id));
            pairs.emplace_back(std::move(key), static_cast<int>(id));
        }
    }

    if (max_id < 0) return false;
    id_to_piece_.resize(static_cast<size_t>(max_id + 1));
    for (auto& kv : pairs) {
        id_to_piece_[static_cast<size_t>(kv.second)] = kv.first;
        piece_to_id_.emplace(std::move(kv.first), kv.second);
    }
    IK_LOG_INFO("Tokenizer", "Loaded ", pairs.size(), " BPE tokens from ", path);
    return true;
}

std::vector<int> InklingTokenizer::encode(const std::string& text) const {
    std::vector<int> ids;
    if (text.empty()) return ids;

    if (piece_to_id_.empty()) {
        // Deterministic UTF-8 byte fallback
        ids.reserve(text.size());
        for (unsigned char c : text) {
            ids.push_back(static_cast<int>(c) + 1);
        }
        return ids;
    }

    // Greedy longest-match BPE encoding over loaded vocab
    size_t i = 0;
    while (i < text.size()) {
        const size_t max_len = std::min<size_t>(32, text.size() - i);
        bool matched = false;
        for (size_t len = max_len; len >= 1; --len) {
            auto it = piece_to_id_.find(text.substr(i, len));
            if (it != piece_to_id_.end()) {
                ids.push_back(it->second);
                i += len;
                matched = true;
                break;
            }
        }
        if (!matched) {
            ids.push_back(static_cast<unsigned char>(text[i]));
            ++i;
        }
    }
    return ids;
}

std::string InklingTokenizer::decode_token(int token_id) const {
    if (token_id >= 0 && static_cast<size_t>(token_id) < id_to_piece_.size()) {
        const std::string& p = id_to_piece_[static_cast<size_t>(token_id)];
        if (!p.empty()) return p;
    }
    return "[" + std::to_string(token_id) + "]";
}

std::string InklingTokenizer::decode(const std::vector<int>& tokens) const {
    std::string out;
    for (int t : tokens) {
        out += decode_token(t);
    }
    return out;
}

}  // namespace inkling2
