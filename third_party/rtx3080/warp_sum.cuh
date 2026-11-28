#pragma once
// From zapabob/rtx3080-cuda135-kernels 13c0771, src/memory_bound_ampere.cu. See LICENSE.
namespace rtx3080::detail {
__device__ __forceinline__ float warp_reduce_sum(float val) {
    constexpr unsigned int kFullMask = 0xffffffffU;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}
}
