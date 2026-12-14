# CIP-0064 Phase-1 gate binaries

Curated set for the first ASan (+ LSan on Linux) soft gate. Prefer fast, high-coverage unit binaries before the full matio suite.

## Tier A — always in soft gate

| Binary | Why |
|--------|-----|
| `testMatrix` | `CMatrix` ownership / BLAS glue |
| `testKern` | Kernels including compound/tensor `unique_ptr` |
| `testNoise` | Noise models + transforms |
| `testNdlutil` | RNG / util (prior “leak” was state, not heap) |
| `testTransform` | Parameter transforms |

Build example (matio fixtures required for these binaries):

```bash
make clean
make USE_MATIO=1 SANITIZE=address testMatrix testKern testNoise testNdlutil testTransform
# Linux (LSan source of truth):
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
LSAN_OPTIONS=suppressions=tools/lsan.supp:exitcode=1 \
  ./testMatrix && ./testKern && ./testNoise && ./testNdlutil && ./testTransform
# macOS Homebrew GCC: ASan works; LSan at exit can hang — use detect_leaks=0 locally:
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 ./testNdlutil
```

**Phase 0 smoke (2026-12-14, macOS arm64 Homebrew g++-16):** `make USE_MATIO=1 SANITIZE=address testNdlutil` → 0 failures under ASan with `detect_leaks=0`.

## Tier B — expand once Tier A is green

| Binary | Why |
|--------|-----|
| `testCGp` | Dense / sparse GP paths; inducing ownership |
| `testGp` | Older GP smoke |
| `testSvgp` | Variational sparse |
| `testInterchange` | Stream round-trips (alloc churn) |
| `testOptimisable` | L-BFGS / SCG scratch (prior leak class) |

## Tier C — later / memcheck subset

Full `make USE_MATIO=1 CHECKS=full run-matio-tests` under ASan is desirable but expensive; promote pieces as soft-gate runtime allows. Memcheck nightly can take a smaller subset (`testMatrix`, `testKern`, `testCGp`).

## Non-goals for first gate

- Building the Python `gpc` extension under ASan
- macOS as a required LSan host
