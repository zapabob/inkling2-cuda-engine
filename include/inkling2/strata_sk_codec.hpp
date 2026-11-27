#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define INKLING2_CODEC_HD __host__ __device__
#else
#define INKLING2_CODEC_HD
#endif

namespace inkling2::sk {

// A 256-weight block stores one FP16 scale, four byte subscales and separate bitplanes.
INKLING2_CODEC_HD constexpr int block_bytes(int bits) {
    return 6 + 32 * bits;
}

// Expert down-projection rows are packed in pairs across their shared midpoint
// block. Trunk and gate/up projections use one row per group.
INKLING2_CODEC_HD constexpr int column_in_group(int row, int column, int width, int rows_per_group) {
    return (row % rows_per_group) * width + column;
}

INKLING2_CODEC_HD constexpr float weight(const uint8_t* block, int bits, int index, float scale) {
    const uint8_t* payload = block + 6;
    int q;
    if (bits >= 4) {
        q = (payload[index >> 1] >> ((index & 1) * 4)) & 15;
        if (bits == 5) q |= ((payload[128 + (index >> 3)] >> (index & 7)) & 1) << 4;
        if (bits == 6) q |= ((payload[128 + (index >> 2)] >> ((index & 3) * 2)) & 3) << 4;
    } else {
        q = (payload[index >> 2] >> ((index & 3) * 2)) & 3;
        if (bits == 3) {
            q |= ((payload[64 + (index >> 3)] >> (index & 7)) & 1) << 2;
        }
    }
    const float subscale = static_cast<float>(block[2 + (index >> 6)]) / 255.0f;
    const float center = static_cast<float>((1 << bits) - 1) * 0.5f;
    return (static_cast<float>(q) - center) * (scale * subscale);
}

}  // namespace inkling2::sk

#undef INKLING2_CODEC_HD
