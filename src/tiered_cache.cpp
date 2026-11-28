#include "inkling2/tiered_cache.hpp"
#include "inkling2/logging.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <string_view>

namespace inkling2 {

TieredExpertCache::~TieredExpertCache() {
    shutdown();
}

void TieredExpertCache::shutdown() noexcept {
    if (dma_stream_ != nullptr) cudaStreamSynchronize(dma_stream_);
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
    scratch_.clear();
    origin_reader_ = nullptr;
#ifdef _WIN32
    cached_origin_.close();
#endif
    slots_.clear();
    filled_.clear();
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
    if (table.empty()) return false;
    stage_stride_ = std::max_element(table.begin(), table.end(), [](const auto& a, const auto& b) {
        return a.total_bytes < b.total_bytes;
    })->total_bytes;
    if (!stage_stride_ || stage_stride_ > 8 * 1024 * 1024 || stage_stride_ % 4096 != 0) return false;
    const size_t stage_bytes = kMaxTopK * stage_stride_;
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

    const size_t max_vram_chunks = effective_vram / kVramChunkBytes;
    const size_t max_ram_chunks = effective_ram / kRamChunkBytes;
    bool vram_capped = false;
    bool ram_capped = false;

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
        if (sz == 0 || sz > stage_stride_ || sz % 4096 != 0 || table[idx].offset_in_sec3 % 4096 != 0) {
            IK_LOG_ERROR("TieredCache", "Invalid expert block geometry: ", idx);
            shutdown();
            return false;
        }
        if (cur_vchunk < vram_chunks_.size() && cur_voff + sz > kVramChunkBytes) {
            ++cur_vchunk;
            cur_voff = 0;
        }
        if (cur_vchunk == vram_chunks_.size() && cur_vchunk < max_vram_chunks && !vram_capped) {
            uint8_t* ptr = nullptr;
            if (cudaMalloc(&ptr, kVramChunkBytes) == cudaSuccess) {
                vram_chunks_.push_back(ptr);
            } else {
                (void)cudaGetLastError();
                vram_capped = true;
                IK_LOG_WARN("TieredCache", "VRAM chunk allocation stopped at ", cur_vchunk, " chunks");
            }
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
        if (cur_rchunk == ram_chunks_.size() && cur_rchunk < max_ram_chunks && !ram_capped) {
            auto* ptr = static_cast<uint8_t*>(OsRuntime::alloc_pinned_aligned(kRamChunkBytes));
            if (ptr) {
                ram_chunks_.push_back(ptr);
            } else {
                (void)cudaGetLastError();
                ram_capped = true;
            }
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

    if (stats_.nvme_experts) scratch_.open(ExpertScratch::configured_roots(), n_exp, 256ULL * 1024 * 1024);
    origin_reader_ = &file.reader();
#ifdef _WIN32
    const char* cached = nullptr;
    if (file.config().build_tier == "SQ-15") cached = std::getenv("INKLING2_SQ15_CACHED_READS");
    if (file.config().build_tier == "SQ-20" && file.layout() == StrataLayout::Page16K)
        cached = std::getenv("INKLING2_SQV2_20_CACHED_READS");
    if (stats_.nvme_experts && cached && std::string_view(cached) == "1") {
        if (cached_origin_.open_cached_view(file.reader())) {
            origin_reader_ = &cached_origin_;
            IK_LOG_INFO("TieredCache", "Using the Windows file cache for nonresident ", file.config().build_tier, " experts");
        } else {
            IK_LOG_WARN("TieredCache", "Cached view unavailable, keeping direct expert reads");
        }
    }
#endif
    stats_.vram_bytes = vram_used;
    stats_.ram_bytes = ram_used;

    IK_LOG_INFO("TieredCache",
                "Placement plan for ", file.config().build_tier,
                ": VRAM=", stats_.vram_experts, " experts (", (vram_used / (1024.0 * 1024.0 * 1024.0)),
                " GiB across ", vram_chunks_.size(), " chunks), "
                "PinnedRAM=", stats_.ram_experts, " experts (", (ram_used / (1024.0 * 1024.0 * 1024.0)),
                " GiB across ", ram_chunks_.size(), " chunks), "
                "DirectNVMe=", stats_.nvme_experts, " experts");

    const char* eager = std::getenv("INKLING2_SQV2_20_EAGER_PRELOAD");
    if (file.layout() == StrataLayout::Page16K && file.config().build_tier == "SQ-20" &&
        !(eager && std::string_view(eager) == "1")) {
        filled_.assign(n_exp, 0);
        IK_LOG_INFO("TieredCache", "Reserved expert slots; populating directly from the model on first route");
        return true;
    }
    const uint64_t sec3_base = file.sec3_file_offset();

    // Placement follows model priority. Preload the selected bodies in physical file order.
    const auto by_file_offset = [&](size_t left, size_t right) {
        return table[left].offset_in_sec3 < table[right].offset_in_sec3;
    };
    std::sort(vram_list.begin(), vram_list.end(), by_file_offset);
    std::sort(ram_list.begin(), ram_list.end(), by_file_offset);

    // Populate Tier 0 (VRAM) using Direct NVMe -> Pinned Staging -> Async PCIe DMA pipeline
    if (!vram_list.empty()) {
        IK_LOG_INFO("TieredCache", "Loading ", vram_list.size(), " experts into VRAM via Direct NVMe + Async DMA...");
        constexpr size_t kBatch = 8;
        int buf = 0;
        for (size_t i = 0; i < vram_list.size(); i += kBatch) {
            // A host buffer can be overwritten only after its previous DMA has completed.
            if (i >= 2 * kBatch && cudaStreamSynchronize(dma_stream_) != cudaSuccess) {
                IK_LOG_ERROR("TieredCache", "CUDA expert upload did not complete");
                shutdown();
                return false;
            }
            const size_t count = std::min(kBatch, vram_list.size() - i);
            std::vector<DirectNvmeReader::ReadReq> reqs;
            reqs.reserve(count);
            for (size_t j = 0; j < count; ++j) {
                const size_t idx = vram_list[i + j];
                const auto& e = table[idx];
                reqs.push_back({
                    sec3_base + e.offset_in_sec3,
                    h_stage_[buf] + j * stage_stride_,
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
                if (cudaMemcpyAsync(vram_chunks_[sl.chunk_idx] + sl.slab_offset,
                    h_stage_[buf] + j * stage_stride_, sl.bytes,
                    cudaMemcpyHostToDevice, dma_stream_) != cudaSuccess) {
                    IK_LOG_ERROR("TieredCache", "CUDA rejected expert upload: ", idx);
                    shutdown();
                    return false;
                }
            }
            buf ^= 1;
        }
        if (cudaStreamSynchronize(dma_stream_) != cudaSuccess) {
            IK_LOG_ERROR("TieredCache", "Final CUDA expert upload did not complete");
            shutdown();
            return false;
        }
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

bool TieredExpertCache::fill_resident(int layer, const int* ids, int count, int buf, bool& queued_dma) {
    if (filled_.empty()) return true;
    const auto& table = file_->expert_table();
    const size_t layer_base = static_cast<size_t>(layer) * file_->config().n_routed_experts;
    std::array<int, kMaxTopK> pending{};
    int n = 0;
    for (int i = 0; i < count; ++i) {
        const size_t idx = layer_base + ids[i];
        if (!filled_[idx] && slots_[idx].tier != ExpertTier::Nvme &&
            std::none_of(pending.begin(), pending.begin() + n, [&](int j) { return ids[j] == ids[i]; }))
            pending[n++] = i;
    }
    if (!n) return true;
    std::sort(pending.begin(), pending.begin() + n, [&](int a, int b) {
        return table[layer_base + ids[a]].offset_in_sec3 < table[layer_base + ids[b]].offset_in_sec3;
    });
    std::vector<DirectNvmeReader::ReadReq> reads;
    reads.reserve(n);
    for (int j = 0; j < n; ++j) {
        const int i = pending[j];
        const size_t idx = layer_base + ids[i];
        const auto& slot = slots_[idx];
        uint8_t* destination = slot.tier == ExpertTier::Vram ?
            h_stage_[buf] + static_cast<size_t>(i) * stage_stride_ : ram_chunks_[slot.chunk_idx] + slot.slab_offset;
        reads.push_back({file_->sec3_file_offset() + table[idx].offset_in_sec3, destination, slot.bytes});
    }
    const auto start = std::chrono::steady_clock::now();
    if (!file_->reader().read_batch_async(reads)) {
        IK_LOG_ERROR("TieredCache", "First-use expert read failed for layer ", layer);
        return false;
    }
    stats_.origin_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    for (int j = 0; j < n; ++j) {
        const size_t idx = layer_base + ids[pending[j]];
        const auto& slot = slots_[idx];
        if (slot.tier == ExpertTier::Vram) {
            if (cudaMemcpyAsync(vram_chunks_[slot.chunk_idx] + slot.slab_offset, reads[j].dst_aligned,
                                slot.bytes, cudaMemcpyHostToDevice, dma_stream_) != cudaSuccess) return false;
            stats_.dma_bytes_transferred += slot.bytes;
            queued_dma = true;
        }
        filled_[idx] = 1;
        ++stats_.resident_fills;
        stats_.nvme_bytes_read += slot.bytes;
    }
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
    if (k < 1 || k > kMaxTopK || layer < 0 || layer >= file_->config().num_hidden_layers ||
        std::any_of(expert_ids, expert_ids + k, [&](int id) { return id < 0 || id >= n_exp_layer; })) return false;
    if (!fill_resident(layer, expert_ids, k, buf, need_dma_sync)) return false;

    for (int i = 0; i < k; ++i) {
        const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(n_exp_layer) +
                           static_cast<size_t>(expert_ids[i]);
        const auto& sl = slots_[idx];
        out_descs[i] = &table[idx];

        if (sl.tier == ExpertTier::Vram) {
            out_dev_ptrs[i] = vram_chunks_[sl.chunk_idx] + sl.slab_offset;
            ++stats_.vram_hits;
        } else if (sl.tier == ExpertTier::PinnedRam) {
            uint8_t* dst = d_stage_[buf] + static_cast<size_t>(i) * stage_stride_;
            if (cudaMemcpyAsync(dst, ram_chunks_[sl.chunk_idx] + sl.slab_offset, sl.bytes,
                cudaMemcpyHostToDevice, dma_stream_) != cudaSuccess) return false;
            out_dev_ptrs[i] = dst;
            ++stats_.ram_dma_hits;
            stats_.dma_bytes_transferred += sl.bytes;
            need_dma_sync = true;
        } else {
            uint8_t* h_dst = h_stage_[buf] + static_cast<size_t>(i) * stage_stride_;
            const int medium = scratch_.read(idx, h_dst, sl.bytes);
            if (medium >= 0) {
                auto* dst = d_stage_[buf] + static_cast<size_t>(i) * stage_stride_;
                if (cudaMemcpyAsync(dst, h_dst, sl.bytes, cudaMemcpyHostToDevice, dma_stream_) != cudaSuccess) return false;
                out_dev_ptrs[i] = dst;
                ++stats_.scratch_hits[static_cast<size_t>(medium)];
                stats_.dma_bytes_transferred += sl.bytes;
                need_dma_sync = true;
                continue;
            }
            nvme_reqs.push_back({sec3_base + table[idx].offset_in_sec3, h_dst, sl.bytes});
            nvme_slots.push_back(i);
            ++stats_.nvme_hits;
            stats_.nvme_bytes_read += sl.bytes;
        }
    }

    if (!nvme_reqs.empty()) {
        // Sort NVMe cold-miss reads by physical file offset ascending for sequential SSD queue efficiency
        std::vector<size_t> io_order(nvme_reqs.size());
        std::iota(io_order.begin(), io_order.end(), 0);
        std::sort(io_order.begin(), io_order.end(), [&](size_t a, size_t b) {
            return nvme_reqs[a].offset < nvme_reqs[b].offset;
        });
        std::vector<DirectNvmeReader::ReadReq> sorted_reqs;
        std::vector<int> sorted_slots;
        sorted_reqs.reserve(nvme_reqs.size());
        sorted_slots.reserve(nvme_slots.size());
        for (size_t idx_io : io_order) {
            sorted_reqs.push_back(nvme_reqs[idx_io]);
            sorted_slots.push_back(nvme_slots[idx_io]);
        }
        const auto read_start = std::chrono::steady_clock::now();
        if (!origin_reader_->read_batch_async(sorted_reqs)) {
            return false;
        }
        stats_.origin_wait_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - read_start).count());
        for (size_t j = 0; j < sorted_slots.size(); ++j) {
            const int slot = sorted_slots[j];
            const size_t idx = static_cast<size_t>(layer) * n_exp_layer + expert_ids[slot];
            scratch_.remember(idx, sorted_reqs[j].dst_aligned, sorted_reqs[j].bytes_aligned);
            uint8_t* d_dst = d_stage_[buf] + static_cast<size_t>(slot) * stage_stride_;
            if (cudaMemcpyAsync(d_dst, sorted_reqs[j].dst_aligned, sorted_reqs[j].bytes_aligned,
                cudaMemcpyHostToDevice, dma_stream_) != cudaSuccess) return false;
            out_dev_ptrs[slot] = d_dst;
            stats_.dma_bytes_transferred += sorted_reqs[j].bytes_aligned;
        }
        need_dma_sync = true;
    }

    if (need_dma_sync) {
        return cudaEventRecord(dma_done_ev_, dma_stream_) == cudaSuccess &&
               cudaStreamWaitEvent(compute_stream, dma_done_ev_, 0) == cudaSuccess;
    }
    return true;
}

}  // namespace inkling2
