#pragma once

#include "inkling2/strata_format.hpp"
#include "inkling2/expert_scratch.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace inkling2 {

enum class ExpertTier : uint8_t {
    Unloaded  = 0,
    Vram      = 1,  // Tier 0: Resident in RTX 5060 Ti GDDR7 VRAM
    PinnedRam = 2,  // Tier 1: Resident in 4KB-aligned CUDA Pinned Host RAM (async PCIe DMA)
    Nvme      = 3,  // Tier 2: Direct NVMe Overlapped streaming (for SQ-20 on tight RAM)
};

struct TieredCacheStats {
    size_t total_experts = 0;
    size_t vram_experts = 0;
    size_t ram_experts = 0;
    size_t nvme_experts = 0;
    size_t vram_bytes = 0;
    size_t ram_bytes = 0;
    uint64_t vram_hits = 0;
    uint64_t ram_dma_hits = 0;
    uint64_t nvme_hits = 0;  // Original model reads (legacy counter name).
    std::array<uint64_t, ExpertScratch::media_count> scratch_hits{};
    uint64_t dma_bytes_transferred = 0;
    uint64_t nvme_bytes_read = 0;
    uint64_t origin_wait_ns = 0;
    uint64_t resident_fills = 0;
};

/// 3-Tier (VRAM -> Pinned Host RAM -> Direct NVMe) MoE Expert Cache for SC117 SQ-10 / SQ-15 / SQ-20.
/// Uses the v1.1 section 3 load order to keep the highest-priority experts resident in VRAM,
/// warm experts in page-locked host RAM for overlapped PCIe DMA, and cold experts on Direct NVMe.
class TieredExpertCache {
public:
    TieredExpertCache() = default;
    ~TieredExpertCache();

    TieredExpertCache(const TieredExpertCache&) = delete;
    TieredExpertCache& operator=(const TieredExpertCache&) = delete;

    /// Allocate Tier 0 (VRAM) + Tier 1 (Pinned RAM) slabs and populate experts by priority_rank.
    bool initialize(const StrataFile& file, size_t vram_budget_bytes, size_t ram_budget_bytes);

    void shutdown() noexcept;

    /// Fetch up to Top-8 experts for a layer onto device pointers.
    /// - Tier 0 experts return their resident device pointer immediately (zero copy).
    /// - Tier 1 experts issue async PCIe H2D DMA into the double-buffered VRAM staging slab.
    /// - Tier 2 experts issue parallel Direct NVMe overlapped reads into pinned staging -> async H2D DMA.
    bool acquire_experts(int layer,
                         const int* expert_ids,
                         int k,
                         cudaStream_t compute_stream,
                         const uint8_t* out_dev_ptrs[8],
                         const ExpertIndexEntry* out_descs[8]);

    TieredCacheStats stats() const noexcept { return stats_; }

private:
    struct SlotMeta {
        ExpertTier tier = ExpertTier::Unloaded;
        uint32_t chunk_idx = 0;
        uint64_t slab_offset = 0;
        uint32_t bytes = 0;
    };

    ExpertScratch scratch_;
#ifdef _WIN32
    DirectNvmeReader cached_origin_;
#endif
    const DirectNvmeReader* origin_reader_ = nullptr;
    const StrataFile* file_ = nullptr;
    // Windows WDDM-safe multi-chunk VRAM slabs (512 MiB per chunk avoids single-block WDDM alloc failures)
    static constexpr size_t kVramChunkBytes = 512ULL * 1024ULL * 1024ULL;
    static constexpr size_t kRamChunkBytes  = 256ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t*> vram_chunks_;
    std::vector<uint8_t*> ram_chunks_;

    // Double-buffered Top-8 staging is sized from the validated expert directory.
    size_t stage_stride_ = 0;
    static constexpr int kMaxTopK = 8;
    uint8_t* d_stage_[2] = {nullptr, nullptr};
    uint8_t* h_stage_[2] = {nullptr, nullptr};
    int stage_buf_idx_ = 0;

    cudaStream_t dma_stream_ = nullptr;
    cudaEvent_t dma_done_ev_ = nullptr;

    // Empty for eager models. A reserved slot becomes readable after its first successful fill.
    std::vector<uint8_t> filled_;
    bool fill_resident(int layer, const int* ids, int count, int buf, bool& queued_dma);
    std::vector<SlotMeta> slots_;
    TieredCacheStats stats_{};
};

}  // namespace inkling2
