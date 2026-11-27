#pragma once

#include <array>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <vector>

namespace inkling2 {

// Private, per-model-load spill files. The OS deletes each file on close or process exit.
class ExpertScratch {
public:
    static constexpr size_t media_count = 3;
    struct Location { int medium = -1; long offset = 0; };
    using Roots = std::array<std::filesystem::path, media_count>;

    void open(const Roots& roots, size_t entries, size_t per_medium_limit);
    void clear() noexcept;
    int read(size_t expert, void* destination, size_t bytes);
    void remember(size_t expert, const void* source, size_t bytes);
    static Roots configured_roots();
private:
    struct Close { void operator()(std::FILE* f) const noexcept { std::fclose(f); } };
    struct Medium {
        std::filesystem::path root;
        std::unique_ptr<std::FILE, Close> file;
        size_t used = 0;
    };
    std::array<Medium, media_count> media_;
    std::vector<Location> locations_;
    size_t limit_ = 0;
};

}  // namespace inkling2
