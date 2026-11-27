# Inkling2 CUDA Engine

Inkling2 is a native C++20 and CUDA 13.5 runtime for SC117 Inkling-2-Mini `.strata` v1.1 models on Blackwell `sm_120a`. The decoder uses Q8 row projections, S_K and NVFP4 experts, a K8V8 cache, and the model’s short convolution, depth mixing and cross-pass controllers. The model execution follows the [Strata Inkling2 implementation](https://github.com/zapabob/Strata/tree/c99ade621e1b6852a8abab8316d88b9c9f0bca16/engine/src/inkling2).

Expert weights can reside in VRAM, page-locked host memory or a direct-I/O file. Windows uses overlapped file reads. Linux uses `O_DIRECT` and `io_uring` where supported, with checked buffered reads available for USB filesystems.

## Build and test

Use `serve-token-ids MODEL --context 131072` or `generate-token-ids MODEL --context 131072` to select a 131,072-token window, including reserved output. Omitting the flag preserves the 4,096-token CLI default. The model manifest must support the selected length. The desktop automatically sizes its worker to fit the conversation.

SC117 has 48 logical layer visits. Each of the 40 sliding-window visits keeps up to 1,024 positions in a circular K8/V8 cache. The eight global visits keep every position in the selected context. At 131,072 positions the KV buffers and scales use 2,301,100,032 bytes. Weights, staging, activations and CUDA allocations are additional. The CUDA suite probes global attention at the last supported position and local attention after the circular cache wraps.

Use CUDA Toolkit 13.5, an `sm_120a` GPU and driver, CMake 3.28 or newer, Ninja and a C++20 compiler. On Windows, run from the x64 Visual Studio Developer PowerShell. Start a release qualification in a fresh build directory. Linux also needs the OpenSSL 3 and liburing development packages. Both platforms load the Zstandard runtime when opening a `.strata` model.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DINKLING2_RELEASE_MODEL=/path/to/model.strata
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

Use the original SQ-10 model and its sibling `tokenizer.json` for the release suite. With the model supplied, CTest checks CUDA kernels, all 3,072 routed expert records, and greedy generation against the Strata reference. On a Windows RTX 5060 Ti, the arithmetic fixture returned the digit `4` and stopped within the eight-token limit. The [Inkling2-OS project](https://github.com/zapabob/inkling2-os) runs both repositories’ tests before packaging the paired release.

### Windows release workflow

Pushes to `main` and pull requests run the Linux CUDA 13.5 build and exercise the native
token protocol on a hosted CPU runner before packaging the source. The hardware release
suite below additionally checks CUDA execution and generation with the original weights.

From the [Inkling2-OS checkout](https://github.com/zapabob/inkling2-os), run
`scripts/qualify-native-pair.ps1 -WindowsOnly` against this engine checkout and all three
SC117 model files. Each model must return the reference token and stop, both in a fresh
process and after an intervening request to a resident worker. After the engine and OS suites
pass, commit and push both tested trees. Use the OS promotion script with `-Stage Install`
to install the tested binaries over the local pair and retain the previous copies.
After verifying chat on the installed port, run `-Stage Publish` with a fresh Windows tag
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

For applications, `generate-token-ids` accepts a tab-separated line containing the token limit, comma-separated stop IDs and comma-separated prompt IDs. It returns the finish reason and generated IDs. Inkling2-OS uses the model’s own template and matching tokenizer on both sides of that protocol. The current adapter uses a 4,096-token context. Long-context and physical Linux inference require their own validation.

## Licence

MIT. Refer to the individual model and NVIDIA distribution terms for weights and driver components.
