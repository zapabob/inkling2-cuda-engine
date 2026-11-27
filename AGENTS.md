# Project Baseline: inkling2-cuda-engine

This project adheres strictly to `C:\Users\downl\AGENTS.md` and `C:\Users\downl\_docs\sop\SOP-CPP.md`.

## Target Platform
- GPU: NVIDIA GeForce RTX 5060 Ti 16GB (Blackwell `sm_120a`, CUDA 13.5 Tensor Cores)
- CPU: AMD Ryzen 6-core / 12-thread (AVX2, Win32 thread affinity & IOCP)
- OS: Windows 11 (Direct NVMe Overlapped I/O, Pinned Host Memory, WDDM VRAM budgeting)
- Target Models: SC117 Inkling-2-Mini `.strata` v1.1 series (`SQ-10`, `SQ-15`, `SQ-20`)

## Engineering Rules
- C++20 + CUDA 13.5 (`sm_120a`), zero compiler warnings under `/W4`.
- All operational output goes through `inkling2::Logger` (`logging.hpp`); raw `printf`/`std::cout` for operational logging is prohibited.
- Deterministic RAII resource ownership for Win32 HANDLEs, CUDA streams/events/allocations, and mapped views.
- Every substantive change is logged under `_docs/YYYY-MM-DD_<feature>_<AI>.md`.
