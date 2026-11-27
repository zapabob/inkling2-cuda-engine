#include "inkling2/os_runtime.hpp"
#include "inkling2/logging.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <liburing.h>
#include <openssl/evp.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace inkling2 {
namespace {

constexpr size_t sector_alignment = 4096;
constexpr size_t chunk_limit = 64 * 1024 * 1024;

bool in_file(uint64_t offset, size_t bytes, uint64_t file_size) {
    return offset <= file_size && bytes <= file_size - offset;
}

bool aligned_read(uint64_t offset, const void* destination, size_t bytes) {
    return offset % sector_alignment == 0 && bytes % sector_alignment == 0 &&
           reinterpret_cast<uintptr_t>(destination) % sector_alignment == 0;
}

bool read_at(int fd, uint64_t offset, void* destination, size_t bytes) {
    auto* output = static_cast<uint8_t*>(destination);
    while (bytes > 0) {
        const auto read = pread(fd, output, std::min(bytes, chunk_limit), static_cast<off_t>(offset));
        if (read < 0 && errno == EINTR) continue;
        if (read <= 0) return false;
        const auto count = static_cast<size_t>(read);
        offset += count;
        output += count;
        bytes -= count;
    }
    return true;
}

size_t available_ram() {
    std::ifstream memory("/proc/meminfo");
    std::string key;
    size_t value = 0;
    while (memory >> key >> value) {
        if (key == "MemAvailable:") return value * 1024;
        memory.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0;
}

class ReadRing {
public:
    explicit ReadRing(unsigned depth) : available_(io_uring_queue_init(depth, &ring_, 0) == 0) {}
    ~ReadRing() { if (available_) io_uring_queue_exit(&ring_); }
    ReadRing(const ReadRing&) = delete;
    ReadRing& operator=(const ReadRing&) = delete;

    bool available() const { return available_; }
    io_uring& get() { return ring_; }

private:
    io_uring ring_{};
    bool available_;
};

}  // namespace

OsRuntime::OsRuntime() = default;
OsRuntime::~OsRuntime() = default;

bool OsRuntime::initialize() {
    const auto flags = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync | cudaDeviceMapHost);
    if (flags != cudaSuccess && flags != cudaErrorSetOnActiveProcess) {
        IK_LOG_WARN("OsRuntime", "cudaSetDeviceFlags: ", cudaGetErrorString(flags));
    }
    const auto status = cudaSetDevice(0);
    if (status != cudaSuccess) {
        IK_LOG_ERROR("OsRuntime", "cudaSetDevice: ", cudaGetErrorString(status));
        return false;
    }
    profile_ = probe_hardware();
    IK_LOG_INFO("OsRuntime", "Linux CUDA device ", profile_.gpu_name,
                " driver=", profile_.cuda_driver_version, " runtime=", profile_.cuda_runtime_version,
                " available VRAM MiB=", profile_.vram_free_bytes / (1024 * 1024));
    return true;
}

bool OsRuntime::pin_current_thread(uint32_t logical_core_id) {
    if (logical_core_id >= CPU_SETSIZE) return false;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(logical_core_id, &mask);
    return sched_setaffinity(0, sizeof(mask), &mask) == 0;
}

HardwareProfile OsRuntime::probe_hardware() const {
    HardwareProfile result = profile_;
    const auto cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus > 0) result.logical_cpus = static_cast<uint32_t>(cpus);
    struct sysinfo info {};
    if (sysinfo(&info) == 0) result.ram_total_bytes = info.totalram * info.mem_unit;
    result.ram_avail_bytes = available_ram();
    result.high_priority_enabled = sched_getscheduler(0) == SCHED_FIFO;
    cudaDriverGetVersion(&result.cuda_driver_version);
    cudaRuntimeGetVersion(&result.cuda_runtime_version);
    cudaDeviceProp gpu{};
    if (cudaGetDeviceProperties(&gpu, 0) == cudaSuccess) {
        result.gpu_name = gpu.name;
        result.sm_major = gpu.major;
        result.sm_minor = gpu.minor;
        result.sm_count = gpu.multiProcessorCount;
    }
    cudaMemGetInfo(&result.vram_free_bytes, &result.vram_total_bytes);
    return result;
}

size_t OsRuntime::recommended_vram_budget_bytes(size_t reserve_mib) const {
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return 0;
    constexpr size_t mib_bytes = 1024 * 1024;
    if (reserve_mib >= free_bytes / mib_bytes) return 0;
    return free_bytes - reserve_mib * mib_bytes;
}

void* OsRuntime::alloc_pinned_aligned(size_t bytes) {
    if (bytes == 0 || bytes > std::numeric_limits<size_t>::max() - sector_alignment) return nullptr;
    const auto aligned = (bytes + sector_alignment - 1) & ~(sector_alignment - 1);
    void* memory = nullptr;
    if (cudaHostAlloc(&memory, aligned, cudaHostAllocDefault) == cudaSuccess) {
        if (aligned_read(0, memory, aligned)) return memory;
        cudaFreeHost(memory);
    }
    return posix_memalign(&memory, sector_alignment, aligned) == 0 ? memory : nullptr;
}

void OsRuntime::free_pinned_aligned(void* memory) noexcept {
    if (!memory) return;
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, memory) == cudaSuccess && attributes.type == cudaMemoryTypeHost) {
        cudaFreeHost(memory);
    } else {
        std::free(memory);
    }
}

bool OsRuntime::sha256_bytes(const void* data, size_t length, uint8_t output[32]) {
    size_t digest_length = 0;
    return EVP_Q_digest(nullptr, "SHA256", nullptr, data, length, output, &digest_length) == 1 && digest_length == 32;
}

std::string OsRuntime::bytes_to_hex(const uint8_t* data, size_t length) {
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (size_t index = 0; index < length; ++index) hex << std::setw(2) << static_cast<unsigned>(data[index]);
    return hex.str();
}

DirectNvmeReader::~DirectNvmeReader() { close(); }

bool DirectNvmeReader::is_open() const noexcept { return buffered_fd_ >= 0; }

bool DirectNvmeReader::open(const std::string& path) {
    close();
    constexpr int flags = O_RDONLY | O_CLOEXEC | O_NONBLOCK;
    buffered_fd_ = ::open(path.c_str(), flags);
    struct stat buffered {};
    if (buffered_fd_ < 0 || fstat(buffered_fd_, &buffered) != 0 || !S_ISREG(buffered.st_mode)) {
        close();
        return false;
    }
    file_size_ = static_cast<uint64_t>(buffered.st_size);
    direct_fd_ = ::open(path.c_str(), flags | O_DIRECT);
    struct stat direct {};
    if (direct_fd_ >= 0 && (fstat(direct_fd_, &direct) != 0 || direct.st_dev != buffered.st_dev ||
                            direct.st_ino != buffered.st_ino || direct.st_size != buffered.st_size)) {
        ::close(direct_fd_);
        direct_fd_ = -1;
    }
    return true;
}

void DirectNvmeReader::close() noexcept {
    if (direct_fd_ >= 0) ::close(direct_fd_);
    if (buffered_fd_ >= 0) ::close(buffered_fd_);
    direct_fd_ = buffered_fd_ = -1;
    file_size_ = 0;
}

bool DirectNvmeReader::read_aligned(uint64_t offset, void* destination, size_t bytes) const {
    if (!is_open() || !aligned_read(offset, destination, bytes) || !in_file(offset, bytes, file_size_)) return false;
    return (direct_fd_ >= 0 && read_at(direct_fd_, offset, destination, bytes)) ||
           read_at(buffered_fd_, offset, destination, bytes);
}

bool DirectNvmeReader::read_exact(uint64_t offset, void* destination, size_t bytes) const {
    return is_open() && in_file(offset, bytes, file_size_) && read_at(buffered_fd_, offset, destination, bytes);
}

bool DirectNvmeReader::read_batch_async(const std::vector<ReadReq>& requests) const {
    if (requests.empty()) return true;
    const auto read_sequentially = [this, &requests] {
        return std::all_of(requests.begin(), requests.end(), [this](const ReadReq& request) {
            return read_aligned(request.offset, request.dst_aligned, request.bytes_aligned);
        });
    };
    if (direct_fd_ < 0 || requests.size() > 256) return read_sequentially();
    for (const auto& request : requests) {
        if (!in_file(request.offset, request.bytes_aligned, file_size_) ||
            !aligned_read(request.offset, request.dst_aligned, request.bytes_aligned)) return false;
        if (request.bytes_aligned > chunk_limit) return read_sequentially();
    }
    ReadRing ring(static_cast<unsigned>(requests.size()));
    if (!ring.available()) return read_sequentially();
    for (size_t index = 0; index < requests.size(); ++index) {
        const auto& request = requests[index];
        auto* entry = io_uring_get_sqe(&ring.get());
        if (!entry) return false;
        io_uring_prep_read(entry, direct_fd_, request.dst_aligned, static_cast<unsigned>(request.bytes_aligned), request.offset);
        io_uring_sqe_set_data64(entry, index);
    }
    const int submitted = io_uring_submit(&ring.get());
    if (submitted < 0) return false;
    bool complete = static_cast<size_t>(submitted) == requests.size();
    for (int index = 0; index < submitted; ++index) {
        io_uring_cqe* completion = nullptr;
        int status;
        do { status = io_uring_wait_cqe(&ring.get(), &completion); } while (status == -EINTR);
        if (status < 0) return false;
        const auto& request = requests[io_uring_cqe_get_data64(completion)];
        complete &= completion->res == static_cast<int>(request.bytes_aligned);
        io_uring_cqe_seen(&ring.get(), completion);
    }
    return complete;
}

}  // namespace inkling2
