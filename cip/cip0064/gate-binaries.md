# CIP-0064 ASan / LSan / memcheck gate binaries

Curated sets for the hard ASan (+ LSan on Linux) merge jobs and the soft Valgrind memcheck subset. Prefer fast, high-coverage unit binaries before the full matio suite.

## Tier A — hard job `asan-tier-a`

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

## Tier B — hard job `asan-tier-b`

| Binary | Why |
|--------|-----|
| `testCGp` | Dense / sparse GP paths; inducing ownership |
| `testGp` | Older GP smoke |
| `testSvgp` | Variational sparse |
| `testInterchange` | Stream round-trips (alloc churn) |
| `testOptimisable` | L-BFGS / SCG scratch (prior leak class) |

Harness note: Tier A/B tests use `addKern(std::unique_ptr<CKern>(…))` so the cloning overload does not orphan temporaries. Stream-loaded `CGp` takes ownership of `pkern` / `pnoise` (`ownKernel` / `ownNoise`).

```bash
make USE_MATIO=1 SANITIZE=address \
  testCGp testGp testSvgp testInterchange testOptimisable
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
LSAN_OPTIONS=suppressions=tools/lsan.supp:exitcode=1 \
  ./testOptimisable && ./testGp && ./testCGp && ./testSvgp && ./testInterchange
```

## Tier C — hard job `asan-tier-c`

The `svgp`, `deepgp` and `bgplvm` commands, run through `scripts/smoke_*.sh`. A leak makes the command exit with an error, which stops the script. A leak in a run that is expected to fail is not seen.

## Python — hard job `asan-python`

`python/scripts/check_leaks.py` creates, trains and discards each `gpc` model class 20 times and fails if a block is lost in most of them. One-off allocations by Python and pybind11 are ignored, so it needs no suppressions; the price is that a one-off leak in `gpc` is not seen. It first loses some memory on purpose, and fails if it cannot see it.

```bash
make SANITIZE=address libgp.a && make -C python SANITIZE=address   # Linux
PYTHONPATH=python python python/scripts/check_leaks.py
# macOS: use an ordinary build; the script calls the system `leaks` tool.
```

A new model class needs a case in the script.

## Memcheck subset — soft job `memcheck` (schedule / dispatch)

| Binary | Why |
|--------|-----|
| `testMatrix` | Baseline allocator / BLAS |
| `testKern` | Kernel graph + transforms |
| `testOptimisable` | Optimiser scratch buffers |

```bash
make USE_MATIO=1 testMatrix testKern testOptimisable
valgrind --leak-check=full --show-leak-kinds=definite \
  --errors-for-leak-kinds=definite --error-exitcode=1 \
  --suppressions=tools/valgrind.supp \
  ./testMatrix
# likewise for testKern, testOptimisable
```

## Later expansion

Full `make USE_MATIO=1 CHECKS=full run-matio-tests` under ASan remains desirable but expensive; promote pieces as runtime allows. GPLVM / IVM / PPA owners stay deferred ([ownership-inventory.md](./ownership-inventory.md)).

## Non-goals for the hard bar

- macOS as a required LSan host
- Failing merges on “still reachable” / memcheck nightly softness
