# Inkling2 CUDA Engine (`inkling2-cuda-engine`)

> **A specialised, from-scratch C++20 and CUDA 13.5 (`sm_120a`) inference engine engineered expressly for SC117 Inkling-2-Mini (`.strata` v1.1) on NVIDIA Blackwell Tensor Cores.**

---

## Overview

`inkling2-cuda-engine` is a standalone native runtime written in modern C++20 and Blackwell-targeted CUDA 13.5 PTX. Rather than wrapping a general-purpose framework, it is tailored directly to the **SC117 Inkling-2-Mini** looped Mixture-of-Experts (`inkling2_loop`) architecture and the `.strata` v1.1 container format (`SQ-10`, `SQ-15`, and `SQ-20` builds).

Every layer of the stack—from 64-byte header verification and Zstandard manifest deserialisation through to three-tier expert caching and inline `mma.sync` Tensor Core instructions—has been designed for deterministic behaviour, zero compiler warnings, and predictable hardware utilisation.

---

## Architectural Highlights

### 1. Native CUDA 13.5 Blackwell (`sm_120a`) Tensor Core Kernels
- **BF16 MMA**: `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
- **INT8 MMA**: `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
- **NVFP4 Block-Scaled MMA**: `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`
- **Decode GEMV Suite**: `__dp4a` `Q8_ROW`, `SF4`/`NVFP4` (E2M1 + UE4M3 block-16 scales), `S2_K` / `S3_K` / `S6_K` low-bit superblock kernels, and `F32` projections.

### 2. SC117 `inkling2_loop` Model Primitives
- **48 Logical Layers**: 6 Prelude layers (`0..5`), 12 Loop Core layers (`6..17`) executed across 3 recurrent passes via a Rank-64 Loop Controller, and 6 Coda layers (`18..23`).
- **Attention & Memory Efficiency**: Grouped-Query Attention (GQA) with `K8V8` quantised KV cache, learned attention sinks, Q/K L2 norm clipping, `SConv4` short causal convolution, and soft-capped SwiGLU.
- **MoE Routing**: Deterministic Top-8 routing across 128 experts (`H=2304`, `FF=1152`, `V=201024`).

### 3. Three-Tier Expert Cache & OS-Level Optimisations
- **Tier 0 (VRAM Slabs)**: 512 MiB multi-chunk allocations designed to avoid WDDM single-allocation fragmentation on Windows whilst maximising GPU residency.
- **Tier 1 (Pinned Host RAM)**: 256 MiB page-locked slabs supporting asynchronous `cudaMemcpyAsync` DMA transfers.
- **Tier 2 (Direct NVMe)**: Unbuffered storage fallback for cold experts exceeding RAM capacity.
- **Structured Logging**: Thread-safe, timestamped diagnostics via `IK_LOG_*` (no ad-hoc `stdout` output in operational paths).

---

## Verified Benchmarks (RTX 5060 Ti 16 GB · CUDA 13.5 `sm_120a`)

All Tensor Core unit tests (`inkling2-tests.exe`) pass with **`max_abs_err = 0`** across BF16, INT8, and NVFP4 reference checks.

| Kernel / Operation | Instruction / Mode | Measured Throughput |
| :--- | :--- | ---: |
| **BF16 Tensor Core GEMM** | `mma.sync m16n8k16` (`1024×2304×2304`) | ~8.56 TFLOPS |
| **INT8 Tensor Core GEMM** | `mma.sync m16n8k32` (`1024×2304×2304`) | ~16.90 TOPS |
| **NVFP4 Tensor Core GEMM** | `mma.sync m16n8k64.block_scale.4X` (`1024×2304×2304`) | ~29.99 TFLOPS |
| **48-Layer Looped MoE Bench** | SC117 `SQ-10` (VRAM + PinnedRAM + DirectNVMe) | Verified End-to-End |

---

## Building from Source

### Prerequisites
- **GPU**: NVIDIA Blackwell architecture (`sm_120a`, e.g. GeForce RTX 50-series)
- **Toolkit**: NVIDIA CUDA Toolkit 13.5 (`nvcc`)
- **Compiler**: Visual Studio 2022 (`cl.exe` with C++20) on Windows, or GCC/Clang with C++20 on Linux
- **Compression**: `libzstd` (resolved dynamically at runtime for `.strata` v1.1 footer manifests)

### Windows Build (MSVC 2022 + CUDA 13.5)
```powershell
.\build.bat
```

### CMake Build
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

---

## Usage

```powershell
# Verify BF16 / INT8 / NVFP4 Blackwell Tensor Core correctness
.\bin\inkling2-tests.exe

# Run live CUDA 13.5 sm_120a Tensor Core micro-benchmarks
.\bin\inkling2-engine.exe bench-tc

# Inspect a .strata v1.1 header, manifest, and architecture metadata
.\bin\inkling2-engine.exe inspect path\to\Inkling-2-Mini-SQ-10.strata

# Benchmark 48 logical layers with the three-tier expert cache
.\bin\inkling2-engine.exe bench path\to\Inkling-2-Mini-SQ-10.strata 16

# Run persistent VRAM-resident daemon mode
.\bin\inkling2-engine.exe daemon path\to\Inkling-2-Mini-SQ-10.strata
```

---

## Repository Layout

```text
include/inkling2/   Public C++20 & CUDA headers (kernels, cache, .strata parser, tokeniser)
src/                Engine implementation, CUDA 13.5 sm_120a kernels, CLI entrypoint
tests/              Deterministic Tensor Core and runtime verification suite
CMakeLists.txt      Cross-platform CMake configuration
build.bat           Reproducible Windows MSVC 2022 + CUDA 13.5 build script
```

---

## Companion Operating System

For the full WDDM-free Linux AI-Native Appliance OS, Strata-aligned CLI, macOS-inspired Web Console, 45 MiB compressed memory subsystem, and online Dynamic LoRA integration, kindly refer to **[`inkling2-os`](https://github.com/zapabob/inkling2-os)**.

## Licence

Distributed under the MIT Licence.
