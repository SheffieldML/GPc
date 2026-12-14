# CIP-0064 ASan / LSan gate binaries

Curated sets for the soft ASan (+ LSan on Linux) jobs. Prefer fast, high-coverage unit binaries before the full matio suite.

## Tier A — soft job `asan-tier-a`

| Binary | Why |
|--------|-----|
| `testMatrix` | `CMatrix` ownership / BLAS glue |
| `testKern` | Kernels including compound/tensor `unique_ptr` |
| `testNoise` | Noise models + transforms |
| `testNdlutil` | RNG / util (prior “leak” was state, not heap) |
| `testTransform` | Parameter transforms |

```bash
make clean
make USE_MATIO=1 SANITIZE=address testMatrix testKern testNoise testNdlutil testTransform
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
LSAN_OPTIONS=suppressions=tools/lsan.supp:exitcode=1 \
  ./testMatrix && ./testKern && ./testNoise && ./testNdlutil && ./testTransform
# macOS Homebrew GCC: use detect_leaks=0 (LSan at exit can hang).
```

## Tier B — soft job `asan-tier-b` (2026-12-14)

| Binary | Why |
|--------|-----|
| `testCGp` | Dense / sparse GP paths; inducing ownership |
| `testGp` | Older GP smoke |
| `testSvgp` | Variational sparse |
| `testInterchange` | Stream round-trips (alloc churn) |
| `testOptimisable` | L-BFGS / SCG scratch (prior leak class) |

Harness note: Tier B tests use `addKern(std::unique_ptr<CKern>(…))` so the cloning overload does not orphan temporaries.

```bash
make USE_MATIO=1 SANITIZE=address \
  testCGp testGp testSvgp testInterchange testOptimisable
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
LSAN_OPTIONS=suppressions=tools/lsan.supp:exitcode=1 \
  ./testOptimisable && ./testGp && ./testCGp && ./testSvgp && ./testInterchange
```

## Tier C — later / memcheck subset

Full `make USE_MATIO=1 CHECKS=full run-matio-tests` under ASan is desirable but expensive; promote pieces as soft-gate runtime allows. Memcheck nightly can take a smaller subset (`testMatrix`, `testKern`, `testCGp`).

## Non-goals for the current soft bar

- Building the Python `gpc` extension under ASan
- macOS as a required LSan host
- Hard-failing merge on Tier B until Phase 2
