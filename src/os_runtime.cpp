#include "inkling2/os_runtime.hpp"
#include "inkling2/logging.hpp"

#include <cuda_runtime.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace inkling2 {

namespace {

constexpr size_t kSectorAlign = 4096;

bool try_enable_lock_memory_privilege() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
        return false;
    }
    LUID luid{};
    bool ok = false;
    if (LookupPrivilegeValueA(nullptr, SE_LOCK_MEMORY_NAME, &luid)) {
        TOKEN_PRIVILEGES tp{};
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Luid = luid;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        if (AdjustTokenPrivileges(token, FALSE, &tp, sizeof(tp), nullptr, nullptr)) {
            ok = (GetLastError() == ERROR_SUCCESS);
        }
    }
    CloseHandle(token);
    return ok;
}

}  // namespace

OsRuntime::OsRuntime() = default;

OsRuntime::~OsRuntime() = default;

bool OsRuntime::initialize() {
    // 1. Elevate process priority to reduce OS scheduler jitter during token decode.
    if (SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS)) {
        profile_.high_priority_enabled = true;
    } else {
        IK_LOG_WARN("OsRuntime", "Could not set HIGH_PRIORITY_CLASS (err=", GetLastError(), ")");
    }

    // 2. Attempt to enable Large Pages privilege (succeeds if SeLockMemoryPrivilege is granted).
    profile_.large_pages_enabled = try_enable_lock_memory_privilege();

    int device_count = 0;
    auto status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess) {
        IK_LOG_ERROR("OsRuntime", "CUDA device enumeration failed: ", cudaGetErrorString(status));
        return false;
    }

    // This binary contains sm_120a kernels. Prefer memory capacity for the resident
    // KV cache and expert weights, with CUDA enumeration order breaking ties.
    int device = -1;
    size_t largest_memory = 0;
    for (int ordinal = 0; ordinal < device_count; ++ordinal) {
        cudaDeviceProp properties{};
        status = cudaGetDeviceProperties(&properties, ordinal);
        if (status != cudaSuccess) {
            IK_LOG_WARN("OsRuntime", "CUDA device ", ordinal, " properties: ", cudaGetErrorString(status));
            continue;
        }
        if (properties.major == 12 && properties.minor == 0 &&
            properties.totalGlobalMem > largest_memory) {
            device = ordinal;
            largest_memory = properties.totalGlobalMem;
        }
    }
    if (device < 0) {
        IK_LOG_ERROR("OsRuntime", "No available CUDA device supports the sm_120a build");
        return false;
    }

    // Apply blocking synchronization to the selected context before making it current.
    status = cudaInitDevice(device, cudaDeviceScheduleBlockingSync | cudaDeviceMapHost,
                            cudaInitDeviceFlagsAreValid);
    if (status != cudaSuccess && status != cudaErrorSetOnActiveProcess) {
        IK_LOG_ERROR("OsRuntime", "CUDA device ", device, " initialization failed: ", cudaGetErrorString(status));
        return false;
    }
    status = cudaSetDevice(device);
    if (status != cudaSuccess) {
        IK_LOG_ERROR("OsRuntime", "CUDA device ", device, " selection failed: ", cudaGetErrorString(status));
        return false;
    }

    profile_ = probe_hardware();
    IK_LOG_INFO("OsRuntime",
                "Initialized: CUDA ordinal=", device, " GPU=", profile_.gpu_name,
                " sm_", profile_.sm_major, profile_.sm_minor,
                " (", profile_.sm_count, " SMs)",
                " CUDA driver=", profile_.cuda_driver_version,
                " runtime=", profile_.cuda_runtime_version,
                " VRAM=", (profile_.vram_free_bytes / (1024 * 1024)), "/",
                (profile_.vram_total_bytes / (1024 * 1024)), " MiB",
                " RAM=", (profile_.ram_avail_bytes / (1024 * 1024)), "/",
                (profile_.ram_total_bytes / (1024 * 1024)), " MiB",
                " CPUs=", profile_.logical_cpus,
                " HighPrio=", (profile_.high_priority_enabled ? "ON" : "OFF"),
                " LargePages=", (profile_.large_pages_enabled ? "ON" : "OFF"));
    return true;
}

bool OsRuntime::pin_current_thread(uint32_t logical_core_id) {
    if (logical_core_id >= 64) {
        return false;
    }
    const DWORD_PTR mask = (static_cast<DWORD_PTR>(1) << logical_core_id);
    return SetThreadAffinityMask(GetCurrentThread(), mask) != 0;
}

HardwareProfile OsRuntime::probe_hardware() const {
    HardwareProfile hp = profile_;

    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    hp.logical_cpus = si.dwNumberOfProcessors;

    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        hp.ram_total_bytes = static_cast<size_t>(ms.ullTotalPhys);
        hp.ram_avail_bytes = static_cast<size_t>(std::min(ms.ullAvailPhys, ms.ullAvailPageFile));
    }

    cudaDriverGetVersion(&hp.cuda_driver_version);
    cudaRuntimeGetVersion(&hp.cuda_runtime_version);

    int device = -1;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        hp.gpu_name = prop.name;
        hp.sm_major = prop.major;
        hp.sm_minor = prop.minor;
        hp.sm_count = prop.multiProcessorCount;
    }
    cudaMemGetInfo(&hp.vram_free_bytes, &hp.vram_total_bytes);
    return hp;
}

size_t OsRuntime::recommended_vram_budget_bytes(size_t reserve_mib) const {
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        return 0;
    }
    const size_t reserve_b = reserve_mib * 1024ULL * 1024ULL;
    // Never exceed 92% of total VRAM under WDDM to avoid catastrophic PCIe shared-memory paging.
    const size_t wddm_cap = static_cast<size_t>(static_cast<double>(total_b) * 0.92);
    const size_t safe_free = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (!GlobalMemoryStatusEx(&memory)) return 0;
    // WDDM consumes system commit for device allocations. Leave room for pinned RAM and the host.
    const auto commit_budget = static_cast<size_t>(memory.ullAvailPageFile / 2);
    return std::min({safe_free, wddm_cap, commit_budget});
}

void* OsRuntime::alloc_pinned_aligned(size_t bytes) {
    const size_t aligned = (bytes + kSectorAlign - 1) & ~(kSectorAlign - 1);
    void* ptr = nullptr;
    // Use cudaHostAllocDefault for WDDM stability (still 4KB-aligned, full-speed async PCIe DMA).
    cudaError_t ce = cudaHostAlloc(&ptr, aligned, cudaHostAllocDefault);
    if (ce != cudaSuccess) {
        IK_LOG_WARN("OsRuntime", "cudaHostAlloc(", aligned, ") returned ", cudaGetErrorString(ce),
                    "; falling back to VirtualAlloc 4KB-aligned host buffer");
        ptr = VirtualAlloc(nullptr, aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (ptr == nullptr) {
            IK_LOG_ERROR("OsRuntime", "VirtualAlloc(", aligned, ") failed (err=", GetLastError(), ")");
        }
    }
    return ptr;
}

void OsRuntime::free_pinned_aligned(void* ptr) noexcept {
    if (ptr != nullptr) {
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess && attr.type == cudaMemoryTypeHost) {
            cudaFreeHost(ptr);
        } else {
            VirtualFree(ptr, 0, MEM_RELEASE);
        }
    }
}

bool OsRuntime::sha256_bytes(const void* data, size_t len, uint8_t out_hash[32]) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    bool ok = false;

    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0) {
        if (BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) == 0) {
            if (BCryptHashData(hash,
                               const_cast<PUCHAR>(static_cast<const UCHAR*>(data)),
                               static_cast<ULONG>(len), 0) == 0 &&
                BCryptFinishHash(hash, out_hash, 32, 0) == 0) {
                ok = true;
            }
            BCryptDestroyHash(hash);
        }
        BCryptCloseAlgorithmProvider(alg, 0);
    }
    return ok;
}

std::string OsRuntime::bytes_to_hex(const uint8_t* data, size_t len) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (size_t i = 0; i < len; ++i) {
        oss << std::setw(2) << static_cast<unsigned>(data[i]);
    }
    return oss.str();
}

// ---------------------------------------------------------------------------
// DirectNvmeReader
// ---------------------------------------------------------------------------

DirectNvmeReader::~DirectNvmeReader() {
    close();
}

bool DirectNvmeReader::is_open() const noexcept {
    return handle_ != nullptr;
}

bool DirectNvmeReader::open(const std::string& path) {
    close();
    // FILE_FLAG_NO_BUFFERING bypasses Windows standby page cache so 10-20GB model reads
    // don't evict application RAM; FILE_FLAG_OVERLAPPED enables parallel NVMe queue depth.
    HANDLE h = CreateFileA(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        IK_LOG_ERROR("DirectNvmeReader", "CreateFileA failed for ", path, " (err=", GetLastError(), ")");
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz)) {
        IK_LOG_ERROR("DirectNvmeReader", "GetFileSizeEx failed (err=", GetLastError(), ")");
        CloseHandle(h);
        return false;
    }
    handle_ = h;
    file_size_ = static_cast<uint64_t>(sz.QuadPart);
    return true;
}

bool DirectNvmeReader::open_cached_view(const DirectNvmeReader& source) {
    if (&source == this || !source.is_open()) return false;
    close();
    HANDLE cached = ReOpenFile(static_cast<HANDLE>(source.handle_), GENERIC_READ,
                               FILE_SHARE_READ, FILE_FLAG_OVERLAPPED);
    if (cached == INVALID_HANDLE_VALUE) return false;
    handle_ = cached;
    file_size_ = source.file_size_;
    return true;
}

void DirectNvmeReader::close() noexcept {
    if (handle_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
        file_size_ = 0;
    }
}

bool DirectNvmeReader::read_aligned(uint64_t offset, void* dst_aligned, size_t bytes_aligned) const {
    if (handle_ == nullptr || (offset % kSectorAlign) != 0 || (bytes_aligned % kSectorAlign) != 0 ||
        (reinterpret_cast<uintptr_t>(dst_aligned) % kSectorAlign) != 0) {
        return false;
    }

    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr) {
        return false;
    }

    size_t done = 0;
    bool ok = true;
    // Chunk reads to <= 64 MiB per ReadFile call for Windows driver stability.
    constexpr size_t kMaxChunk = 64ULL * 1024ULL * 1024ULL;
    while (done < bytes_aligned) {
        const size_t chunk = std::min(kMaxChunk, bytes_aligned - done);
        const uint64_t cur_off = offset + done;

        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
        ov.hEvent = ev;
        ResetEvent(ev);

        DWORD read_now = 0;
        BOOL r = ReadFile(static_cast<HANDLE>(handle_),
                          static_cast<uint8_t*>(dst_aligned) + done,
                          static_cast<DWORD>(chunk),
                          &read_now,
                          &ov);
        if (!r) {
            const DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(static_cast<HANDLE>(handle_), &ov, &read_now, TRUE)) {
                    ok = false;
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if (read_now == 0) {
            ok = false;
            break;
        }
        done += read_now;
    }

    CloseHandle(ev);
    return ok;
}

bool DirectNvmeReader::read_exact(uint64_t offset, void* dst, size_t bytes) const {
    if (handle_ == nullptr || offset + bytes > file_size_) {
        return false;
    }
    const uint64_t aligned_off = offset & ~(static_cast<uint64_t>(kSectorAlign) - 1);
    const size_t head_pad = static_cast<size_t>(offset - aligned_off);
    const size_t aligned_len = ((head_pad + bytes) + kSectorAlign - 1) & ~(kSectorAlign - 1);
    const size_t capped_len = static_cast<size_t>(
        std::min<uint64_t>(aligned_len, ((file_size_ - aligned_off) + kSectorAlign - 1) & ~(kSectorAlign - 1)));

    void* bounce = VirtualAlloc(nullptr, capped_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (bounce == nullptr) {
        return false;
    }
    const bool ok = read_aligned(aligned_off, bounce, capped_len);
    if (ok) {
        std::memcpy(dst, static_cast<const uint8_t*>(bounce) + head_pad, bytes);
    }
    VirtualFree(bounce, 0, MEM_RELEASE);
    return ok;
}

bool DirectNvmeReader::read_batch_async(const std::vector<ReadReq>& reqs) const {
    if (handle_ == nullptr || reqs.empty()) {
        return reqs.empty();
    }
    const size_t n = reqs.size();
    std::vector<OVERLAPPED> ovs(n);
    std::vector<HANDLE> events(n, nullptr);
    size_t submitted = 0;
    bool ok = true;

    for (size_t i = 0; i < n; ++i) {
        events[i] = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (events[i] == nullptr) {
            ok = false;
            break;
        }
        ovs[i] = {};
        ovs[i].Offset = static_cast<DWORD>(reqs[i].offset & 0xFFFFFFFFULL);
        ovs[i].OffsetHigh = static_cast<DWORD>(reqs[i].offset >> 32);
        ovs[i].hEvent = events[i];

        DWORD read_now = 0;
        BOOL r = ReadFile(static_cast<HANDLE>(handle_),
                          reqs[i].dst_aligned,
                          static_cast<DWORD>(reqs[i].bytes_aligned),
                          &read_now,
                          &ovs[i]);
        if (!r) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                IK_LOG_ERROR("DirectNvmeReader", "Async ReadFile[", i, "] failed (err=", err, ")");
                ok = false;
                break;
            }
        }
        ++submitted;
    }

    // A later submission may fail while Windows still owns earlier buffers and events.
    for (size_t i = 0; i < submitted; ++i) {
        DWORD transferred = 0;
        if (!GetOverlappedResult(static_cast<HANDLE>(handle_), &ovs[i], &transferred, TRUE) ||
            transferred != reqs[i].bytes_aligned) {
            ok = false;
        }
    }

    for (HANDLE ev : events) {
        if (ev != nullptr) {
            CloseHandle(ev);
        }
    }
    return ok;
}

}  // namespace inkling2
