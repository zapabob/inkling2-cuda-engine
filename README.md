# Inkling2 CUDA Engine 1.4.0

A C++20 and CUDA 13.5 inference runtime for SC117 Inkling-2-Mini SQ-10, SQ-15 and SQ-20 in Strata v1.1 format. It evaluates 48 logical layer visits on Blackwell `sm_120a` and places routed experts across GPU memory, pinned host RAM and storage. The Windows desktop and its Hermes integration use this runtime.

[Windows engine ZIP and checksum](https://github.com/zapabob/inkling2-cuda-engine/releases/tag/v1.4.0) · [Matching Inkling2 Desktop and installation instructions](https://github.com/zapabob/inkling2-os/releases/tag/v1.4.0)

## Run a model

Extract the engine ZIP into the desktop's `bin` directory. Keep its CUDA and Zstandard DLLs alongside the executable. Supply an original SC117 model locally. The desktop includes the tokenizer and formats requests using the model's own conversation template.

```powershell
./bin/inkling2-engine.exe --version
./bin/inkling2-engine.exe inspect 'C:/Models/SC117/model.strata'
./bin/inkling2-engine.exe bench 'C:/Models/SC117/model.strata' 16
```

`--version` prints `1.4.0`. The decode benchmark reports token rate and expert hits. `bench-tc` measures matrix kernels on synthetic inputs. `bench-replay` uses a fixed sequence of token IDs for comparisons. End-to-end tool latency also includes input processing, storage reads and the client's second model turn.

## Memory and CUDA

The native loader accepts classic 4 KiB SC117 packs and SQv2 packs with 16 KiB pages and tile layout 0, including [Kujira’s CHiPS SQ-20](https://huggingface.co/Kujira/Inkling-2-Mini-Strata-CHiPS-Abliterated). Use `inspect` to read the section geometry, manifest and expert directory. Pass the same file directly to `serve-token-ids` for native decoding. The loader uses the page size from the selected layout to validate each expert payload.

The resident Windows desktop gives SQ-15 expert cache limits of 6,144 MiB VRAM and 2,048 MiB pinned RAM. Cold experts can use a cached read-only Windows handle to the original model. Hot expert preloading still uses direct I/O. The runtime checks available GPU and host memory before allocating.

| Setting | Effect |
|---|---|
| `INKLING2_SQ15_EXPERT_VRAM_MIB`, `INKLING2_SQ15_EXPERT_RAM_MIB` | Per-model caps for SQ-15. |
| `INKLING2_EXPERT_VRAM_MIB`, `INKLING2_EXPERT_RAM_MIB` | General expert limits. Explicit caller limits take precedence over desktop defaults. |
| `INKLING2_SQ15_CACHED_READS` | Set to `1` for Windows file-cache reads of nonresident SQ-15 experts, or `0` for direct reads. |
| `INKLING2_EXPERT_NVME_DIR`, `INKLING2_EXPERT_SATA_DIR`, `INKLING2_EXPERT_USB_DIR` | Existing writable directories for temporary cold-expert caches. Each can hold up to 256 MiB and retains 2 GiB free. |
| `INKLING2_CUDA_GRAPHS`, `INKLING2_Q8_TENSOR_CORES` | Set to `1` to enable optional attention projection graphs or grouped Q8 Tensor Core decoding. Both default off. |
| `INKLING2_SQV2_20_EXPERT_VRAM_MIB`, `INKLING2_SQV2_20_EXPERT_RAM_MIB` | Cap expert storage for 16 KiB SQ-20 models. The engine checks available GPU and host memory after allocating the trunk and KV cache. |
| `INKLING2_SQV2_20_CUDA_GRAPHS`, `INKLING2_SQV2_20_BF16_TENSOR_CORES` | Set either to `1` to replay attention projection graphs or run BF16 attention projections on Tensor Cores. BF16 activations use high and residual components with FP32 accumulation. The standalone engine defaults to off. |
| `INKLING2_SQV2_20_CACHED_READS` | Set to `1` on Windows to allow the file cache to serve experts that exceed both memory tiers. |

The runtime stages BF16, INT8 and NVFP4 matrix tiles in shared memory, vectorizes supported decode projections and orders cold reads by file offset. The kernel library also exposes tiled octonion and triality GEMMs for callers with compatible shapes. Native SC117 generation uses the model's original weights and operators. Request logs include input and output tokens, prefill and decode times, expert hits and time spent reading the original file.

## Native LoRA adapters

Start `serve-token-ids MODEL --context 4096` and send `warmup` before activating an adapter. The resident protocol accepts the following commands, with a literal tab between fields.

| Fields | Result |
|---|---|
| `adapter`, `load`, local file path | Stage a validated IKLORA1 file. |
| `adapter`, `activate` | Match the loaded model dimension and upload the candidate to the GPU. |
| `adapter`, `status` | Inspect staged, active and device-ready status. |
| `adapter`, `deactivate` or `rollback` | Disable the residual or restore the previous snapshot, respectively. |

An active adapter adds a norm-limited low-rank residual to the final hidden state before RMS normalisation. Model weights remain read-only. The default worker has no active adapter. GPU tests compare the residual with a host calculation, including an odd dimension and norm clamping. Task accuracy and behaviour of a trained adapter depend on its weights. The desktop's HTTP learning routes do not activate native worker adapters.

## Context and token protocol

`serve-token-ids MODEL --context 131072` retains weights between requests. `generate-token-ids MODEL` performs one request. The default context is 4,096. Budget up to 1,024 output tokens within the selected window. At 131,072 positions, the global and sliding K8/V8 caches with scales require 2,301,100,032 bytes before weights and working memory.

Send `warmup` on a line to preload a resident worker. For generation, send the output limit, comma-separated stop IDs and comma-separated input IDs as tab-separated fields. An optional fourth field supplies channel header alternatives separated by semicolons. The engine chooses the highest-scoring allowed token at each constrained position, then continues greedy decoding. The response contains a finish reason and token IDs. Each request starts a fresh sequence. Closing stdin releases the worker.

## Build and qualification

Use CMake 3.28 or newer, Ninja, a C++20 compiler and CUDA Toolkit 13.5. Windows builds use x64 Visual Studio Developer PowerShell. Linux builds require OpenSSL 3 and liburing development packages. Both platforms need the Zstandard runtime for model loading.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DINKLING2_RELEASE_MODEL=/path/to/SQ-10.strata
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

CI compiles the Linux CUDA sources and checks the token protocol. Paired Windows qualification additionally runs CUDA numerics and real-model generation on SQ-10, SQ-15 and SQ-20. Short arithmetic, constrained tokens, sequence reset and 131,072-position context checks are covered. Full-window recall and end-to-end performance depend on the workload. See the [paired release procedure](https://github.com/zapabob/inkling2-os/blob/v1.4.0/README.md#publishing-a-windows-pair) and the [Strata reference implementation](https://github.com/zapabob/Strata/tree/c99ade621e1b6852a8abab8316d88b9c9f0bca16/engine/src/inkling2).
