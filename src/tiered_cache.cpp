#include "inkling2/tiered_cache.hpp"
#include "inkling2/logging.hpp"

#include <algorithm>
#include <numeric>

namespace inkling2 {

TieredExpertCache::~TieredExpertCache() {
    shutdown();
}

void TieredExpertCache::shutdown() noexcept {
    if (dma_done_ev_ != nullptr) {
        cudaEventDestroy(dma_done_ev_);
        dma_done_ev_ = nullptr;
    }
    if (dma_stream_ != nullptr) {
        cudaStreamDestroy(dma_stream_);
        dma_stream_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (d_stage_[i] != nullptr) {
            cudaFree(d_stage_[i]);
            d_stage_[i] = nullptr;
        }
        if (h_stage_[i] != nullptr) {
            OsRuntime::free_pinned_aligned(h_stage_[i]);
            h_stage_[i] = nullptr;
        }
    }
    for (uint8_t* chunk : vram_chunks_) {
        if (chunk != nullptr) {
            cudaFree(chunk);
        }
    }
    vram_chunks_.clear();
    for (uint8_t* chunk : ram_chunks_) {
        if (chunk != nullptr) {
            OsRuntime::free_pinned_aligned(chunk);
        }
    }
    ram_chunks_.clear();
    slots_.clear();
}

bool TieredExpertCache::initialize(const StrataFile& file,
                                   size_t vram_budget_bytes,
                                   size_t ram_budget_bytes) {
    shutdown();
    file_ = &file;

    const auto& table = file.expert_table();
    const size_t n_exp = table.size();
    slots_.assign(n_exp, SlotMeta{});
    stats_ = TieredCacheStats{};
    stats_.total_experts = n_exp;

    // Reserve double-buffered staging in VRAM & Pinned RAM for cold misses (SQ-15 / SQ-20).
    const size_t stage_bytes = kMaxTopK * kMaxExpertBlobBytes;  // 48 MiB per buffer
    for (int i = 0; i < 2; ++i) {
        if (cudaMalloc(&d_stage_[i], stage_bytes) != cudaSuccess) {
            IK_LOG_ERROR("TieredCache", "Failed to allocate VRAM staging buffer ", i);
            shutdown();
            return false;
        }
        h_stage_[i] = static_cast<uint8_t*>(OsRuntime::alloc_pinned_aligned(stage_bytes));
        if (h_stage_[i] == nullptr) {
            IK_LOG_ERROR("TieredCache", "Failed to allocate Pinned RAM staging buffer ", i);
            shutdown();
            return false;
        }
    }

    if (cudaStreamCreateWithFlags(&dma_stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&dma_done_ev_, cudaEventDisableTiming) != cudaSuccess) {
        IK_LOG_ERROR("TieredCache", "Failed to create async DMA stream/event");
        shutdown();
        return false;
    }

    // Subtract staging overhead from budgets
    const size_t effective_vram = (vram_budget_bytes > 2 * stage_bytes) ? (vram_budget_bytes - 2 * stage_bytes) : 0;
    const size_t effective_ram = (ram_budget_bytes > 2 * stage_bytes) ? (ram_budget_bytes - 2 * stage_bytes) : 0;

    // Pre-allocate WDDM-safe 512 MiB VRAM chunks (stops gracefully at WDDM limit and clears sticky error).
    const size_t max_vram_chunks = effective_vram / kVramChunkBytes;
    for (size_t c = 0; c < max_vram_chunks; ++c) {
        uint8_t* ptr = nullptr;
        if (cudaMalloc(&ptr, kVramChunkBytes) != cudaSuccess) {
            (void)cudaGetLastError();  // Clear expected WDDM cap error
            IK_LOG_WARN("TieredCache", "WDDM VRAM chunk cap reached at ", vram_chunks_.size(),
                        " chunks (", (vram_chunks_.size() * kVramChunkBytes) / (1024 * 1024), " MiB)");
            break;
        }
        vram_chunks_.push_back(ptr);
    }

    // Pre-allocate OS-safe 256 MiB Pinned RAM chunks
    const size_t max_ram_chunks = effective_ram / kRamChunkBytes;
    for (size_t c = 0; c < max_ram_chunks; ++c) {
        uint8_t* ptr = static_cast<uint8_t*>(OsRuntime::alloc_pinned_aligned(kRamChunkBytes));
        if (ptr == nullptr) {
            (void)cudaGetLastError();
            break;
        }
        ram_chunks_.push_back(ptr);
    }
    (void)cudaGetLastError();

    // Sort experts by Hessian/activation priority_rank ascending (lower rank = hotter expert).
    std::vector<size_t> order(n_exp);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return table[a].priority_rank < table[b].priority_rank;
    });

    size_t cur_vchunk = 0, cur_voff = 0, vram_used = 0;
    size_t cur_rchunk = 0, cur_roff = 0, ram_used = 0;
    std::vector<size_t> vram_list;
    std::vector<size_t> ram_list;

    for (size_t idx : order) {
        const uint32_t sz = table[idx].total_bytes;
        if (cur_vchunk < vram_chunks_.size() && cur_voff + sz > kVramChunkBytes) {
            ++cur_vchunk;
            cur_voff = 0;
        }
        if (cur_vchunk < vram_chunks_.size() && cur_voff + sz <= kVramChunkBytes) {
            slots_[idx] = {ExpertTier::Vram, static_cast<uint32_t>(cur_vchunk), cur_voff, sz};
            cur_voff += sz;
            vram_used += sz;
            vram_list.push_back(idx);
            ++stats_.vram_experts;
            continue;
        }
        if (cur_rchunk < ram_chunks_.size() && cur_roff + sz > kRamChunkBytes) {
            ++cur_rchunk;
            cur_roff = 0;
        }
        if (cur_rchunk < ram_chunks_.size() && cur_roff + sz <= kRamChunkBytes) {
            slots_[idx] = {ExpertTier::PinnedRam, static_cast<uint32_t>(cur_rchunk), cur_roff, sz};
            cur_roff += sz;
            ram_used += sz;
            ram_list.push_back(idx);
            ++stats_.ram_experts;
            continue;
        }
        slots_[idx] = {ExpertTier::Nvme, 0, 0, sz};
        ++stats_.nvme_experts;
    }

    stats_.vram_bytes = vram_used;
    stats_.ram_bytes = ram_used;

    IK_LOG_INFO("TieredCache",
                "Placement plan for ", file.config().build_tier,
                ": VRAM=", stats_.vram_experts, " experts (", (vram_used / (1024.0 * 1024.0 * 1024.0)),
                " GiB across ", vram_chunks_.size(), " WDDM chunks), "
                "PinnedRAM=", stats_.ram_experts, " experts (", (ram_used / (1024.0 * 1024.0 * 1024.0)),
                " GiB across ", ram_chunks_.size(), " chunks), "
                "DirectNVMe=", stats_.nvme_experts, " experts");

    const uint64_t sec3_base = file.sec3_file_offset();

    // Populate Tier 0 (VRAM) using Direct NVMe -> Pinned Staging -> Async PCIe DMA pipeline
    if (!vram_list.empty()) {
        IK_LOG_INFO("TieredCache", "Loading ", vram_list.size(), " experts into VRAM via Direct NVMe + Async DMA...");
        constexpr size_t kBatch = 8;
        int buf = 0;
        for (size_t i = 0; i < vram_list.size(); i += kBatch) {
            const size_t count = std::min(kBatch, vram_list.size() - i);
            std::vector<DirectNvmeReader::ReadReq> reqs;
            reqs.reserve(count);
            for (size_t j = 0; j < count; ++j) {
                const size_t idx = vram_list[i + j];
                const auto& e = table[idx];
                reqs.push_back({
                    sec3_base + e.offset_in_sec3,
                    h_stage_[buf] + j * kMaxExpertBlobBytes,
                    e.total_bytes,
                });
            }
            if (!file.reader().read_batch_async(reqs)) {
                IK_LOG_ERROR("TieredCache", "Direct NVMe batch read failed during VRAM preload");
                shutdown();
                return false;
            }
            for (size_t j = 0; j < count; ++j) {
                const size_t idx = vram_list[i + j];
                const auto& sl = slots_[idx];
                cudaMemcpyAsync(vram_chunks_[sl.chunk_idx] + sl.slab_offset,
                                h_stage_[buf] + j * kMaxExpertBlobBytes,
                                sl.bytes,
                                cudaMemcpyHostToDevice,
                                dma_stream_);
            }
            buf ^= 1;
            if ((i + count) == vram_list.size() || ((i / kBatch) % 64) == 63) {
                cudaStreamSynchronize(dma_stream_);
            }
        }
        cudaStreamSynchronize(dma_stream_);
    }

    // Populate Tier 1 (Pinned RAM) directly from NVMe with zero extra copy
    if (!ram_list.empty()) {
        IK_LOG_INFO("TieredCache", "Loading ", ram_list.size(), " experts into Pinned RAM via Direct NVMe...");
        constexpr size_t kBatch = 16;
        for (size_t i = 0; i < ram_list.size(); i += kBatch) {
            const size_t count = std::min(kBatch, ram_list.size() - i);
            std::vector<DirectNvmeReader::ReadReq> reqs;
            reqs.reserve(count);
            for (size_t j = 0; j < count; ++j) {
                const size_t idx = ram_list[i + j];
                const auto& e = table[idx];
                const auto& sl = slots_[idx];
                reqs.push_back({
                    sec3_base + e.offset_in_sec3,
                    ram_chunks_[sl.chunk_idx] + sl.slab_offset,
                    e.total_bytes,
                });
            }
            if (!file.reader().read_batch_async(reqs)) {
                IK_LOG_ERROR("TieredCache", "Direct NVMe batch read failed during Pinned RAM preload");
                shutdown();
                return false;
            }
        }
    }

    IK_LOG_INFO("TieredCache", "Tiered expert cache ready.");
    return true;
}

bool TieredExpertCache::acquire_experts(int layer,
                                        const int* expert_ids,
                                        int k,
                                        cudaStream_t compute_stream,
                                        const uint8_t* out_dev_ptrs[8],
                                        const ExpertIndexEntry* out_descs[8]) {
    const int n_exp_layer = file_->config().n_routed_experts;
    const auto& table = file_->expert_table();
    const uint64_t sec3_base = file_->sec3_file_offset();

    const int buf = stage_buf_idx_;
    stage_buf_idx_ ^= 1;

    std::vector<DirectNvmeReader::ReadReq> nvme_reqs;
    std::vector<int> nvme_slots;
    bool need_dma_sync = false;

    for (int i = 0; i < k; ++i) {
        const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(n_exp_layer) +
                           static_cast<size_t>(expert_ids[i]);
        const auto& sl = slots_[idx];
        out_descs[i] = &table[idx];

        if (sl.tier == ExpertTier::Vram) {
            out_dev_ptrs[i] = vram_chunks_[sl.chunk_idx] + sl.slab_offset;
            ++stats_.vram_hits;
        } else if (sl.tier == ExpertTier::PinnedRam) {
            uint8_t* dst = d_stage_[buf] + static_cast<size_t>(i) * kMaxExpertBlobBytes;
            cudaMemcpyAsync(dst, ram_chunks_[sl.chunk_idx] + sl.slab_offset, sl.bytes,
                            cudaMemcpyHostToDevice, dma_stream_);
            out_dev_ptrs[i] = dst;
            ++stats_.ram_dma_hits;
            stats_.dma_bytes_transferred += sl.bytes;
            need_dma_sync = true;
        } else {
            uint8_t* h_dst = h_stage_[buf] + static_cast<size_t>(i) * kMaxExpertBlobBytes;
            nvme_reqs.push_back({sec3_base + table[idx].offset_in_sec3, h_dst, sl.bytes});
            nvme_slots.push_back(i);
            ++stats_.nvme_hits;
            stats_.nvme_bytes_read += sl.bytes;
        }
    }

    if (!nvme_reqs.empty()) {
        if (!file_->reader().read_batch_async(nvme_reqs)) {
            return false;
        }
        for (size_t j = 0; j < nvme_slots.size(); ++j) {
            const int slot = nvme_slots[j];
            uint8_t* d_dst = d_stage_[buf] + static_cast<size_t>(slot) * kMaxExpertBlobBytes;
            cudaMemcpyAsync(d_dst, nvme_reqs[j].dst_aligned, nvme_reqs[j].bytes_aligned,
                            cudaMemcpyHostToDevice, dma_stream_);
            out_dev_ptrs[slot] = d_dst;
            stats_.dma_bytes_transferred += nvme_reqs[j].bytes_aligned;
        }
        need_dma_sync = true;
    }

    if (need_dma_sync) {
        cudaEventRecord(dma_done_ev_, dma_stream_);
        cudaStreamWaitEvent(compute_stream, dma_done_ev_, 0);
    }
    return true;
}

}  // namespace inkling2
