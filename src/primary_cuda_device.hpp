#pragma once

#include "inkling2/logging.hpp"
#include <cuda_runtime.h>

namespace inkling2 {
inline int select_primary_cuda_device() {
    int device_count = 0;
    auto status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess) {
        IK_LOG_ERROR("OsRuntime", "CUDA device enumeration failed: ", cudaGetErrorString(status));
        return -1;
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
        return -1;
    }

    // Apply blocking synchronization to the selected context before making it current.
    status = cudaInitDevice(device, cudaDeviceScheduleBlockingSync | cudaDeviceMapHost,
                            cudaInitDeviceFlagsAreValid);
    if (status != cudaSuccess && status != cudaErrorSetOnActiveProcess) {
        IK_LOG_ERROR("OsRuntime", "CUDA device ", device, " initialization failed: ", cudaGetErrorString(status));
        return -1;
    }
    status = cudaSetDevice(device);
    if (status != cudaSuccess) {
        IK_LOG_ERROR("OsRuntime", "CUDA device ", device, " selection failed: ", cudaGetErrorString(status));
        return -1;
    }
    return device;
}
}  // namespace inkling2
