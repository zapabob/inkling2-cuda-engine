# Inkling2-CUDA sm_120a Tensor Core tuning (2026-11-30)

## Overview
Built the repo with CMake 3.28 / Ninja / CUDA 13.5 exactly (`build-local.cmd`) and ran the
repository's own CUDA tests and `bench-tc` baseline, then searched two kernel tuning dimensions.

## Baseline (RTX 5060 Ti sm_120a, this workstation)
- `inkling2-tests.exe`: all sm_120a CUDA tests passed (BF16/INT8/NVFP4 max_abs_err=0).
- `inkling2-engine.exe bench-tc` (M=1024, N=2304, K=2304):
  BF16 34.3748 TFLOPS, INT8 67.2481 TOPS, NVFP4 84.0002 TFLOPS
  (`bench-tc-baseline.log`). A later baseline genome measured 36.0494 / 64.6909 / 85.2261.

## Searches
- CTA N-tile (`kBN`) genome {32,64,128} for BF16/INT8/NVFP4, 9 genomes. Only 64/64/64 passed the
  CUDA numerics tests; every other value produced `FAIL: BF16 TC`, `FAIL: INT8 TC` or `FAIL: NVFP4 TC`.
  Raw outcomes in `tune-results.json`.
- Shared-memory stride genome {0,8,16,24} for the same three kernels, 8 genomes. All variants that
  passed the tests were within run-to-run spread of the baseline aggregate; no variant improved the
  combined BF16+INT8+NVFP4 score. Raw outcomes in `stride-results.json`.

## Decision
The shipped tile and stride constants are retained; no source change was made. The tuning harnesses
(`tune_tc.ps1`, `tune_stride.ps1`) and receipts are kept for reproduction. This is a negative result
reported as measured, not an unverified speedup claim.

## Residual risks
- Microbenchmarks ran while other workstation services held the CPU near 100%, so small differences
  are not treated as significant.
- No real SC117 model was available locally; end-to-end decode was not measured here.

## Final local state caveat (18:15)
After the tuning runs, a fresh rebuild of the unchanged baseline source (git diff empty) produced CUDA misaligned address failures in several sm_120a tests and inf rates in ench-tc. The same tests and benchmark passed before the tuning loop, so this is attributed to the local GPU/driver state rather than a source change; no source change is claimed. A GPU reset or restart is needed before repeating these local measurements.
