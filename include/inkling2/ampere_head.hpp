#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <memory>

namespace inkling2 {
// Vocabulary projection on a companion sm_86 card. Staging also works without peer access.
class AmpereHead {
public:
    AmpereHead();
    ~AmpereHead();
    AmpereHead(const AmpereHead&) = delete;
    AmpereHead& operator=(const AmpereHead&) = delete;
    bool prepare(int rows, int width);
    void reset() noexcept;
    bool active() const noexcept { return static_cast<bool>(state_); }
    bool upload(size_t offset, const void* source, size_t bytes);
    bool project(const float* primary_input, float* primary_logits, cudaStream_t primary_stream);
private:
    struct State;
    std::unique_ptr<State> state_;
};
}
