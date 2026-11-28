#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace inkling2 {

struct HardwareProfile {
    std::string gpu_name;
    int cuda_driver_version = 0;
    int cuda_runtime_version = 0;
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    size_t vram_total_bytes = 0;
    size_t vram_free_bytes = 0;
    size_t ram_total_bytes = 0;
    size_t ram_avail_bytes = 0;
    uint32_t logical_cpus = 0;
    bool large_pages_enabled = false;
    bool high_priority_enabled = false;
};

/// Windows 11 + CUDA 13.5 OS/Hardware-level optimizer:
/// - Process HIGH_PRIORITY_CLASS + timer resolution + thread affinity for 6C/12T Ryzen
/// - SeLockMemoryPrivilege check for Large Pages
/// - Direct NVMe Overlapped Unbuffered I/O (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
/// - WDDM VRAM budget guard to prevent shared-memory thrashing on RTX 5060 Ti 16GB
class OsRuntime {
public:
    OsRuntime();
    ~OsRuntime();

    OsRuntime(const OsRuntime&) = delete;
    OsRuntime& operator=(const OsRuntime&) = delete;

    /// Apply process-level Windows scheduling & memory optimizations.
    bool initialize();

    /// Pin the calling worker thread to a specific logical CPU core (0..11 on 6C/12T Ryzen).
    static bool pin_current_thread(uint32_t logical_core_id);

    /// Query live GPU & host memory telemetry.
    HardwareProfile probe_hardware() const;

    /// Compute safe VRAM budget under Windows WDDM (reserves headroom for desktop compositor + KV).
    size_t recommended_vram_budget_bytes(size_t reserve_mib = 1536) const;

    /// Allocate 4096-byte aligned CUDA pinned host memory for zero-copy PCIe DMA & Direct NVMe I/O.
    static void* alloc_pinned_aligned(size_t bytes);
    static void free_pinned_aligned(void* ptr) noexcept;

    /// Compute SHA-256 via Windows CNG (bcrypt.dll) hardware-accelerated SHA extensions.
    static bool sha256_bytes(const void* data, size_t len, uint8_t out_hash[32]);
    static std::string bytes_to_hex(const uint8_t* data, size_t len);

private:
    HardwareProfile profile_{};
    bool timer_boosted_ = false;
};

/// RAII Win32 Direct NVMe Overlapped File Reader (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED).
/// Designed for 4096-byte aligned .strata v1.1 expert blobs (zero OS page-cache pollution).
class DirectNvmeReader {
public:
    DirectNvmeReader() = default;
    ~DirectNvmeReader();

    DirectNvmeReader(const DirectNvmeReader&) = delete;
    DirectNvmeReader& operator=(const DirectNvmeReader&) = delete;

    bool open(const std::string& path);
#ifdef _WIN32
    /// Open a cached overlapped handle to the same read-only file object.
    bool open_cached_view(const DirectNvmeReader& source);
#endif
    void close() noexcept;
    bool is_open() const noexcept;
    uint64_t file_size() const noexcept { return file_size_; }

    /// Synchronous 4096-aligned direct read into a 4096-aligned (pinned) buffer.
    bool read_aligned(uint64_t offset, void* dst_aligned, size_t bytes_aligned) const;

    /// Unaligned fallback read (handles arbitrary offset/size using an internal aligned bounce buffer).
    bool read_exact(uint64_t offset, void* dst, size_t bytes) const;

    /// Async overlapped batch read using Win32 OVERLAPPED events (saturates NVMe queue depth).
    struct ReadReq {
        uint64_t offset;
        void* dst_aligned;
        size_t bytes_aligned;
    };
    bool read_batch_async(const std::vector<ReadReq>& reqs) const;

private:
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int direct_fd_ = -1;
    int buffered_fd_ = -1;
#endif
    uint64_t file_size_ = 0;
};

}  // namespace inkling2
