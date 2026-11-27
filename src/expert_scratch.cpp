#include "inkling2/expert_scratch.hpp"
#include "inkling2/logging.hpp"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <system_error>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>
#include <windows.h>
#include <bcrypt.h>
#else
#include <unistd.h>
#endif

namespace inkling2 {
namespace fs = std::filesystem;
namespace {
constexpr size_t reserve = 2ULL * 1024 * 1024 * 1024;
constexpr std::array<const char*, 3> variables{
    "INKLING2_EXPERT_NVME_DIR", "INKLING2_EXPERT_SATA_DIR", "INKLING2_EXPERT_USB_DIR"};

std::FILE* open_temporary(const fs::path& root) {
#ifdef _WIN32
    unsigned long long nonce = 0;
    if (BCryptGenRandom(nullptr, reinterpret_cast<PUCHAR>(&nonce), sizeof(nonce),
                        BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) return nullptr;
    const auto path = root / (L"inkling2-experts-" + std::to_wstring(nonce) + L".tmp");
    int fd = -1;
    if (_wsopen_s(&fd, path.c_str(), _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY |
                  _O_TEMPORARY | _O_NOINHERIT, _SH_DENYRW, _S_IREAD | _S_IWRITE) != 0) return nullptr;
    auto* file = _fdopen(fd, "w+b");
    if (!file) _close(fd);
#else
    auto path = (root / "inkling2-experts-XXXXXX").string();
    const int fd = mkstemp(path.data());
    if (fd < 0) return nullptr;
    if (unlink(path.c_str()) != 0) { close(fd); return nullptr; }
    auto* file = fdopen(fd, "w+b");
    if (!file) close(fd);
#endif
    return file;
}
}  // namespace

ExpertScratch::Roots ExpertScratch::configured_roots() {
    Roots result;
    for (size_t i = 0; i < result.size(); ++i) {
        if (const auto* value = std::getenv(variables[i])) result[i] = value;
    }
    return result;
}

void ExpertScratch::clear() noexcept {
    locations_.clear();
    for (auto& medium : media_) medium = {};
}

void ExpertScratch::open(const Roots& roots, size_t entries, size_t per_medium_limit) {
    clear();
    limit_ = std::min(per_medium_limit, static_cast<size_t>(LONG_MAX));
    locations_.resize(entries);
    for (size_t i = 0; i < roots.size(); ++i) {
        std::error_code ec;
        if (!roots[i].is_absolute() || !fs::is_directory(roots[i], ec)) continue;
        const auto root = fs::canonical(roots[i], ec);
        if (ec || std::any_of(media_.begin(), media_.end(), [&](const Medium& m) { return root == m.root; })) continue;
        const auto space = fs::space(root, ec);
        if (ec || space.available <= reserve) continue;
        auto& medium = media_[i];
        medium.file.reset(open_temporary(root));
        if (medium.file) {
            medium.root = root;
            IK_LOG_INFO("ExpertScratch", variables[i], " active at ", root.string());
        }
    }
}

int ExpertScratch::read(size_t expert, void* destination, size_t bytes) {
    if (expert >= locations_.size()) return -1;
    auto& location = locations_[expert];
    if (location.medium < 0) return -1;
    auto& medium = media_[static_cast<size_t>(location.medium)];
    if (medium.file && !std::fseek(medium.file.get(), location.offset, SEEK_SET) &&
        std::fread(destination, 1, bytes, medium.file.get()) == bytes) return location.medium;
    medium.file.reset();  // Removed drive or failed read. The original model is authoritative.
    location = {};
    return -1;
}

void ExpertScratch::remember(size_t expert, const void* source, size_t bytes) {
    if (expert >= locations_.size()) return;
    for (size_t i = 0; i < media_.size(); ++i) {
        auto& medium = media_[i];
        if (!medium.file || bytes > limit_ - medium.used) continue;
        std::error_code ec;
        const auto space = fs::space(medium.root, ec);
        if (ec || space.available <= reserve || space.available - reserve < bytes) continue;
        auto* file = medium.file.get();
        const long offset = static_cast<long>(medium.used);
        if (std::fseek(file, offset, SEEK_SET) || std::fwrite(source, 1, bytes, file) != bytes || std::fflush(file)) {
            medium.file.reset();
            continue;
        }
        medium.used += bytes;
        locations_[expert] = {static_cast<int>(i), offset};
        return;
    }
}
}  // namespace inkling2
