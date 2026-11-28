# Inkling2 CUDA Engine 1.1.0

For Windows on an RTX 5060 Ti 16 GB, download the [engine ZIP](https://github.com/zapabob/inkling2-cuda-engine/releases/tag/v1.1.0) and [Inkling2 Desktop 1.1.0](https://github.com/zapabob/inkling2-os/releases/tag/v1.1.0). Extract the engine ZIP into the desktop's `bin` directory. Run `./bin/inkling2-engine.exe --version` from the desktop directory to check the installed runtime. The expected result is `1.1.0`.

Inkling2 is a native C++20 and CUDA 13.5 runtime for SC117 Inkling-2-Mini `.strata` v1.1 models on Blackwell `sm_120a`. The decoder uses Q8 row projections, S_K and NVFP4 experts, a K8V8 cache, and the model’s short convolution, depth mixing and cross-pass controllers. The model execution follows the [Strata Inkling2 implementation](https://github.com/zapabob/Strata/tree/c99ade621e1b6852a8abab8316d88b9c9f0bca16/engine/src/inkling2).

Expert weights can reside in VRAM, page-locked host memory or a direct-I/O file. Windows uses overlapped file reads. Linux uses `O_DIRECT` and `io_uring` where supported, with checked buffered reads available for USB filesystems.

## Select a context window

Use `serve-token-ids MODEL --context 131072` for a resident worker or `generate-token-ids MODEL --context 131072` for one request. The limit includes the formatted prompt and reserved output. Omitting the flag selects 4,096 tokens. The model manifest must support the selected length. In Inkling2 Desktop, **Context → Auto** sizes the worker for the current conversation. Choose **131,072 tokens** to request that capacity immediately.

SC117 has 48 logical layer visits. Each of the 40 sliding-window visits keeps up to 1,024 positions in a circular K8/V8 cache. The eight global visits keep every position in the selected context. At 131,072 positions the KV buffers and scales use 2,301,100,032 bytes. Weights, staging, activations and CUDA allocations are additional. The CUDA suite probes global attention at the last supported position and local attention after the circular cache wraps.

### Hardware checks for this revision

Windows release qualification runs the three original weights in sequence. Each fresh worker and each 131,072-position resident worker must answer the short arithmetic prompt with `4` and stop. The suite also checks a forced token, a choice scored by the model, sequence reset and the sliding-window boundary. Full-window document recall and throughput remain unmeasured.

## Build and test

Use CUDA Toolkit 13.5, an `sm_120a` GPU and driver, CMake 3.28 or newer, Ninja and a C++20 compiler. On Windows, run from the x64 Visual Studio Developer PowerShell. Start a release qualification in a fresh build directory. Linux also needs the OpenSSL 3 and liburing development packages. Both platforms load the Zstandard runtime when opening a `.strata` model.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DINKLING2_RELEASE_MODEL=/path/to/model.strata
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

Supply the original SQ-10 weights to the release suite. CTest checks CUDA kernels, all 3,072 routed expert records and greedy generation against the Strata reference. The tests pass token IDs directly to the engine. On a Windows RTX 5060 Ti, the arithmetic fixture returned the digit `4` and stopped within the eight-token limit. The paired [Inkling2-OS bridge](https://github.com/zapabob/inkling2-os) embeds the SC117 tokenizer for SQ-10, SQ-15 and SQ-20. It formats conversations and function declarations from clients such as Hermes Agent with the template inside the selected weights.

### Windows release workflow

Pushes to `main` and pull requests run the Linux CUDA 13.5 build and exercise the native
token protocol on a hosted CPU runner before packaging the source. The hardware release
suite below additionally checks CUDA execution and generation with the original weights.

From the [Inkling2-OS checkout](https://github.com/zapabob/inkling2-os), run
`scripts/qualify-native-pair.ps1 -WindowsOnly` against this engine checkout and all three
SC117 model files. Each model must return the reference token and stop, both in a fresh
process and after an intervening request to a resident worker. Main branch CI builds the
candidate. A completed three-model qualification binds that source to the Windows archives.
Use the OS promotion script with `-Stage Install`
to install the tested binaries over the local pair and retain the previous copies.
After verifying chat on the installed port, run `-Stage Publish` with the matching version tag
to publish the matching engine and console archives. The model weights are supplied locally.

## SC117 expert storage

SQ-15 uses SF4 and S3/S4/S5_K experts. SQ-20 uses SF4 and MX8 experts and BF16 embedding and output weights. The native loader sizes its staging buffers from the model directory. Configure `INKLING2_EXPERT_NVME_DIR`, `INKLING2_EXPERT_SATA_DIR` and `INKLING2_EXPERT_USB_DIR` with existing writable directories to cache cold reads. Each cache holds at most 256 MiB per engine process and leaves 2 GiB free. Session files are removed when their handles close. `INKLING2_EXPERT_VRAM_MIB` and `INKLING2_EXPERT_RAM_MIB` can cap the resident allocations.

CUDA 13.5 attention projection graphs and the grouped Q8_ROW INT8 Tensor Core kernel are available with `INKLING2_CUDA_GRAPHS=1` and `INKLING2_Q8_TENSOR_CORES=1`. The Tensor Core path changes the floating-point reduction order. Both options default off. `bench-replay` accepts a comma-separated list of input token IDs for comparisons on a fixed sequence.

## Commands

`serve-token-ids <model.strata>` serves repeated requests on private stdin/stdout pipes.
Send `warmup` on a line to load the model and receive `ready`. Each subsequent line uses
the same token protocol as `generate-token-ids`. The worker resets causal convolution
history and restarts positions at zero for every request. Closing stdin releases the model.

```sh
inkling2-engine inspect /path/to/model.strata
inkling2-engine bench /path/to/model.strata 16
inkling2-engine bench-tc
```

For applications, `generate-token-ids` accepts a tab-separated line containing the output token limit, comma-separated stop IDs and comma-separated prompt IDs. An optional fourth field lists channel headers as semicolon-separated alternatives, each a comma-separated sequence of IDs. The engine takes the highest-scoring allowed token at each header position and then resumes ordinary greedy decoding. Inkling2-OS uses this for automatic text or function selection and applies the model’s chat template and tokenizer. The engine returns the finish reason and generated IDs. Physical Linux generation still needs a hardware run.

## Licence

MIT. Refer to the individual model and NVIDIA distribution terms for weights and driver components.
