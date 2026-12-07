# Inkling2 CUDA Engine 1.5.5

A C++20 and CUDA 13.5 inference runtime for SC117 Inkling-2-Mini SQ-10, SQ-15 and SQ-20 in Strata v1.1 format. It evaluates 48 logical layer visits across a two-GPU workstation: a Blackwell `sm_120a` RTX 5060 Ti runs the transformer, and an Ampere `sm_86` RTX 3080 can run the BF16 vocabulary projection. Routed experts are placed across GPU memory, pinned host RAM and storage.

[Windows engine ZIP and checksum](https://github.com/zapabob/inkling2-cuda-engine/releases/tag/v1.5.5) · [Compatible Inkling2 Desktop 1.5.5](https://github.com/zapabob/inkling2-os/releases/tag/v1.5.5)

## What changed in 1.5.5

This runtime is the CUDA half of the Inkling2 Desktop 1.5.5 pair. It keeps the dual-GPU `sm_120a` + `sm_86` build from 1.5.3 and the wider Ampere GEMM shared-memory padding from 1.5.4. No model numerics changed in 1.5.5; the paired desktop adds native reasoning display and VRAM-release handling. Both GPUs are qualified by the sm_86 companion numerics test and the sm_120a suite.

## Performance in 1.5.4

The sm_86 promoted FP16 Tensor Core GEMM now uses 16 half words of shared-memory padding rather
than 8. On an RTX 3080 companion (M=N=1024, K=2048) the measured rate rose from 73,662 to
109,056 GFLOP/s (+48%) with the same maximum absolute error (0.013450). The change keeps the
accumulation order and model numerics unchanged. All sm_120a CUDA tests and the Ampere GEMM accuracy
test pass; the sm_120a Tensor Core benchmark remains finite.

## Supported GPUs

| GPU | Compute capability | Role |
| --- | --- | --- |
| RTX 5060 Ti 16 GB | `sm_120a` (Blackwell) | Primary device: transformer, KV cache, native BF16/INT8/NVFP4 Tensor Core kernels |
| RTX 3080 10 GB | `sm_86` (Ampere) | Companion device: BF16 vocabulary projection; software NVFP4/FP8 fallbacks for standalone use |

Device discovery prefers Blackwell, then the largest supported device. A single RTX 3080 can run the engine on its own through the software fallbacks. `INKLING2_AMPERE_HEAD=0` disables the companion head. The build contains both `sm_86` and `sm_120a` device code.

## Resident CHiPS prompt processing

The desktop measured the following medians over three repeats per build with a single 131,072-capacity worker per build. The same 29-token `2 + 2` request returned `4` in one output token in all six trials. The RTX 5060 Ti ran the transformer, and the RTX 3080 ran the BF16 output projection. Model, temperature (zero), output limit (eight), and expert placement matched across builds.

| Per repeated request | 1.5.0 | Resident prefix update in 1.5.1 |
| --- | ---: | ---: |
| HTTP round trip | 47.80 s | 3.13 s |
| Input processing | 46.38 s | 1.72 s |
| Generation | 1.39 s | 1.38 s |
| Expert bytes read from the model file | 19.47 GiB | 1.37 GiB |

The updated worker restored 28 of 29 input tokens. End-to-end time fell by 44.67 s (93.46%) for this repeated prompt. When the question changed to `3 + 5`, both builds returned `8`, in 47.79 s and 47.86 s respectively. The longer 131K setting describes available capacity. [Individual measurements through the Windows desktop](https://github.com/zapabob/inkling2-os/blob/v1.5.1/README.md#repeating-a-question-on-the-windows-desktop)

On the local desktop, the resident worker keeps the state immediately before the last input token. The next request may reuse that state when its token IDs begin with the entire saved prefix. The RTX 5060 Ti processes any remaining input. With the RTX 3080 companion enabled, the last input position and subsequent decode positions still run the vocabulary projection, sampling constraints and stop checks for the current request. Earlier CHiPS input positions update the transformer without projecting unused logits.

The worker retains one prefix, including its causal convolution state and existing KV entries. It resets on a mismatch, worker restart, or adapter change. A request whose input plus output budget exceeds the model's sliding attention window uses full prefill, preserving the 131,072 context limit. `reused_prefix` in `RequestTiming` counts restored input tokens. Set `INKLING2_PROMPT_PREFIX_CACHE=0` to disable reuse. Outside local-console mode, the resident worker requires `INKLING2_PROMPT_PREFIX_CACHE=1` to enable it.

## Windows CHiPS cold start on two GPUs

The Windows 1.5.0 engine uses the RTX 5060 Ti for the transformer and can place the 883.4 MiB BF16 vocabulary projection on an RTX 3080. On this Windows host the GPUs exchange activations and logits through pinned host memory. Expert weights stay in their original Strata format and are read the first time the router selects them.

| Time in seconds | Previous local build | Dual GPU and first-use expert loading |
| --- | ---: | ---: |
| Process launch to ready | 128.23 | 21.22 |
| Process launch to the first correct answer | 146.26 | 122.17 |
| Same question again in the resident process | 17.68 | 17.59 |

These are medians of two runs per build in the same Windows boot without another inference worker. The test used the same SATA SSD, CHiPS weights, 4,096 context, 29 input token IDs, eight-token output limit, CUDA Graph and BF16 Tensor Core settings, and expert-memory caps. The prompt was *What is 2 + 2? Reply only with the digit.* Both builds returned **4**. Each cold run started a new engine process with empty GPU and expert caches. The Windows file cache was left in its normal state.

The previous loader spent a median 62.18 seconds reading and placing 2,085 experts in VRAM and 31.80 seconds reading and placing 987 in pinned RAM. First-use loading read 1,690 of 3,072 experts for this prompt, about 8.01 GiB. Some of the old startup wait moves into the first request. The first response took 103.47–140.87 seconds on the new build and 143.68–148.84 seconds on the previous build. A single control run with the new loader and the companion disabled reached ready in 18.37 seconds and returned the first answer in 96.55 seconds. The main startup saving comes from changing when experts are read. The companion moves 883.4 MiB of weights off the primary GPU.

Through the installed Windows desktop at 131,072 context, one cold run per build took 93.71 s and 22.42 s respectively to become ready. The same question returned **4** with a stop token in 121.11 s and 82.25 s respectively, measured from the HTTP request. Both requests contained 29 prompt tokens. Repeating the question on the resident new worker took 22.96 s. The comparison used the compatible-device baseline at `5ad364c` and the new loader and companion at `7959ff5`.

## Run a model

Extract the Windows ZIP into the desktop's `bin` directory. Keep `cudart64_13.dll` and `libzstd.dll` alongside the executable. Supply an original SC117 model locally. The desktop includes the tokenizer and formats requests using the model's own conversation template.

```powershell
./bin/inkling2-engine.exe --version
./bin/inkling2-engine.exe inspect 'C:/Models/SC117/model.strata'
./bin/inkling2-engine.exe bench 'C:/Models/SC117/model.strata' 16
```

`--version` prints `1.5.5`. The decode benchmark reports token rate and expert hits. `bench-tc` measures matrix kernels on synthetic inputs. `bench-replay` uses a fixed sequence of token IDs for comparisons. End-to-end tool latency also includes input processing, storage reads and the client's second model turn.

## Memory and CUDA

Each completed resident request writes a `RequestTiming` record to the engine log. `origin_bytes` and `origin_hits` count reads from the model file. `scratch_nvme_hits`, `scratch_sata_hits` and `scratch_usb_hits` count expert reads served by each configured temporary cache. The weights can stay on the internal NVMe while removable storage supplies a bounded cache.

The native loader accepts classic 4 KiB SC117 packs and SQv2 packs with 16 KiB pages and tile layout 0, including [Kujira’s CHiPS SQ-20](https://huggingface.co/Kujira/Inkling-2-Mini-Strata-CHiPS-Abliterated). Use `inspect` to read the section geometry, manifest and expert directory. Pass the same file directly to `serve-token-ids` for native decoding. The loader uses the page size from the selected layout to validate each expert payload.

The resident Windows desktop gives SQ-15 expert cache limits of 6,144 MiB VRAM and 2,048 MiB pinned RAM. Cold experts can use a cached read-only Windows handle to the original model. Hot expert preloading still uses direct I/O. The runtime checks available GPU and host memory before allocating.

Inkling2 Desktop 1.5.2 leaves the worker unloaded on Windows sign-in and loads it on demand through its loopback bridge. USB scratch is opt-in when launching the Windows console with `-UseUsbCache`. For standalone engine processes, pass a USB scratch directory explicitly through the environment variable below.

| Setting | Effect |
| --- | --- |
| `INKLING2_SQ15_EXPERT_VRAM_MIB`, `INKLING2_SQ15_EXPERT_RAM_MIB` | Per-model caps for SQ-15. |
| `INKLING2_EXPERT_VRAM_MIB`, `INKLING2_EXPERT_RAM_MIB` | General expert limits. Explicit caller limits take precedence over desktop defaults. |
| `INKLING2_SQ15_CACHED_READS` | Set to `1` for Windows file-cache reads of nonresident SQ-15 experts, or `0` for direct reads. |
| `INKLING2_EXPERT_NVME_DIR`, `INKLING2_EXPERT_SATA_DIR`, `INKLING2_EXPERT_USB_DIR` | Existing writable directories for temporary cold-expert caches. Each can hold up to 256 MiB and retains 2 GiB free. |
| `INKLING2_CUDA_GRAPHS`, `INKLING2_Q8_TENSOR_CORES` | Set to `1` to enable optional attention projection graphs or grouped Q8 Tensor Core decoding. Both default off. |
| `INKLING2_AMPERE_HEAD` | A compatible RTX 3080-class companion GPU can run the BF16 vocabulary projection for CHiPS while Blackwell runs the transformer. Set to `0` to use only Blackwell. Device discovery uses compute capability and free memory. |
| `INKLING2_SQV2_20_EAGER_PRELOAD` | CHiPS reserves its expert storage at startup and reads each resident expert on its first route. Set to `1` to load all resident experts before reporting ready. First requests to new experts include their disk-read cost. Request logs include these bytes, wait time and the number of first fills. |
| `INKLING2_SQV2_20_EXPERT_VRAM_MIB`, `INKLING2_SQV2_20_EXPERT_RAM_MIB` | Cap expert storage for 16 KiB SQ-20 models. The engine checks available GPU and host memory after allocating the trunk and KV cache. |
| `INKLING2_SQV2_20_CUDA_GRAPHS`, `INKLING2_SQV2_20_BF16_TENSOR_CORES` | Set either to `1` to replay attention projection graphs or run BF16 attention projections on Tensor Cores. BF16 activations use high and residual components with FP32 accumulation. The standalone engine defaults to off. |
| `INKLING2_SQV2_20_CACHED_READS` | Set to `1` on Windows to allow the file cache to serve experts that exceed both memory tiers. |

The runtime stages BF16, INT8 and NVFP4 matrix tiles in shared memory, vectorizes supported decode projections and orders cold reads by file offset. The kernel library exposes tiled octonion and triality GEMMs for callers with compatible shapes. The sm_86-only library additionally exposes `inkling2::kernels::launch_gemm_fp16acc_promoted_sm86`, a full-rate GeForce FP16-accumulate GEMM that promotes partial sums to FP32 every 128 K elements. It requires M and N divisible by 64 and K divisible by 32, with `B` stored row-major as `[K, N]`. Native SC117 generation keeps the model's original weights and operators; adding this primitive does not change inference numerics. Request logs include input and output tokens, prefill and decode times, expert hits and time spent reading the original file.

## Native LoRA adapters

Start `serve-token-ids MODEL --context 4096` and send `warmup` before activating an adapter. The resident protocol accepts the following commands, with a literal tab between fields.

| Fields | Result |
| --- | --- |
| `adapter`, `load`, local file path | Stage a validated IKLORA1 file. |
| `adapter`, `activate` | Match the loaded model dimension and upload the candidate to the GPU. |
| `adapter`, `status` | Inspect staged, active and device-ready status. |
| `adapter`, `deactivate` or `rollback` | Disable the residual or restore the previous snapshot, respectively. |

An active adapter adds a norm-limited low-rank residual to the final hidden state before RMS normalisation. Model weights remain read-only. The default worker has no active adapter. GPU tests compare the residual with a host calculation, including an odd dimension and norm clamping. Task accuracy and behaviour of a trained adapter depend on its weights. The desktop's HTTP learning routes do not activate native worker adapters.

## Context and token protocol

`serve-token-ids MODEL --context 131072` retains weights between requests. `generate-token-ids MODEL` performs one request. The default context is 4,096. Budget up to 1,024 output tokens within the selected window. At 131,072 positions, the global and sliding K8/V8 caches with scales require 2,301,100,032 bytes before weights and working memory.

Send `warmup` on a line to preload a resident worker. For generation, send the output limit, comma-separated stop IDs and comma-separated input IDs as tab-separated fields. An optional fourth field supplies channel header alternatives separated by semicolons. The engine chooses the highest-scoring allowed token at each constrained position, then continues greedy decoding. The response contains a finish reason and token IDs. Each request uses its own input, output constraints and stop IDs. Closing stdin releases the worker.

## Build and qualification

Use CMake 3.28 or newer, Ninja, a C++20 compiler and CUDA Toolkit 13.5. Windows builds use x64 Visual Studio Developer PowerShell. Linux builds require OpenSSL 3 and liburing development packages. Both platforms need the Zstandard runtime for model loading. The CUDA toolkit must be 13.5 exactly; the build rejects other versions.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=/usr/local/cuda-13.5
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

CI compiles the Linux CUDA sources and checks the token protocol. Paired Windows qualification additionally runs CUDA numerics and real-model generation on SQ-10, SQ-15 and SQ-20. Short arithmetic, constrained tokens, sequence reset and 131,072-position context checks are covered. The sm_86 suite includes the companion vocabulary projection and the promoted FP16 GEMM accuracy test; it skips when no Ampere device is visible. Full-window recall and end-to-end performance depend on the workload. See the [paired release procedure](https://github.com/zapabob/inkling2-os/blob/v1.5.1/README.md#publishing-a-windows-pair) and the [Strata reference implementation](https://github.com/zapabob/Strata/tree/c99ade621e1b6852a8abab8316d88b9c9f0bca16/engine/src/inkling2).

The companion uses the MIT-licensed CUDA device-buffer and stream helpers and warp reduction from [rtx3080-cuda135-kernels](https://github.com/zapabob/rtx3080-cuda135-kernels/tree/13c077106166a89f92adc3a19916a05bb6579c97). The full-rate FP16-accumulate GEMM was ported from the same repository. The BF16 projection reads the original CHiPS weights. Pinned host buffers transfer activations and logits on systems without peer access.

