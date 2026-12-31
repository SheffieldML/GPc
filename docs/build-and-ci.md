# Build and CI

Maintainer notes for how GPc builds and how verification is gated. Short commands live in the [README](../README.md); this page holds the durable decisions behind them.

**Design**: [CIP-0001](../cip/cip0001.md) · [CIP-0002](../cip/cip0002.md) · [CIP-0004](../cip/cip0004.md) · [CIP-0006](../cip/cip0006.md) · [CIP-0010](../cip/cip0010.md) · [CIP-0011](../cip/cip0011.md) · [CIP-0013](../cip/cip0013.md) · [CIP-0020](../cip/cip0020.md) · [CIP-0021](../cip/cip0021.md) · [CIP-0025](../cip/cip0025.md) · [CIP-002B](../cip/cip002B.md) · [CIP-002C](../cip/cip002C.md) · [CIP-002D](../cip/cip002D.md) · [CIP-002E](../cip/cip002E.md) · [CIP-0056](../cip/cip0056.md)  
**Requirements**: [REQ-0001](../requirements/req0001_contemporary-build.md) · [REQ-0002](../requirements/req0002_runnable-verification.md) · [REQ-0004](../requirements/req0004_modern-cpp-toolchain.md) · [REQ-0007](../requirements/req0007_competitive-default-build.md)  
**Compression**: [compression-checklist-000A-0052.md](./compression-checklist-000A-0052.md)

## Platforms and make fragments

- **Blessed path is still make.** Default include is `make.linux` (Ubuntu / Actions). Copy `make.osx` to `make.inc` on Homebrew macOS. `make.inc` is gitignored. Compile / Reference / Coverage CI use this path.
- **Optional thin CMake** ([CIP-0020](../cip/cip0020.md) / [CIP-002D](../cip/cip002D.md)): `cmake -B build -DCMAKE_PREFIX_PATH="$(brew --prefix openblas)" && cmake --build build` builds `libgp` and CLI smoke targets (`gp`, and optionally `ivm` / `gplvm` / `bgplvm` / `ppa`). On macOS, pass Homebrew `g++-N` / `gfortran-N` (or rely on `GPC_PREFER_HOMEBREW_GCC`) so C++ and Fortran ABIs match `make.osx`. Default build type is **RelWithDebInfo** (`-O2 -g`, cheap `GPC_CHECKS=1`). `CMAKE_BUILD_TYPE=Release` maps to `make RELEASE=1` checks-off semantics; `-DGPC_CHECKS=2` maps to `make CHECKS=full`; `-DGPC_USE_MATIO=ON` maps to `_NDLMATIO`. Sources are listed in [`cmake/GpcSources.cmake`](../cmake/GpcSources.cmake). CMake CI ([CIP-0021](../cip/cip0021.md) Phase 2, [`cmake-ci.yml`](../.github/workflows/cmake-ci.yml)): hard-fail **Compile** smoke (configure / build / CLI help); **CTest** stays soft under the [2026-12-07 waiver](../cip/cip0021.md#phase-2-waiver-2026-12-07); makefile **Reference** remains the authoritative numeric gate.
- **Windows (experimental, [CIP-002B](../cip/cip002B.md)):** CMake only — MSVC `cl` + Intel Fortran `ifx` + OpenBLAS (vcpkg). No blessed `make.win`. Actions job `windows-msvc-cmake` in `compile.yml` is a **soft gate** (`continue-on-error`) until Phase B soak. CI uses vcpkg’s **files** binary cache under `vcpkg-binary-cache/`, with explicit `actions/cache/restore` + `save` after the vcpkg install (`x-gha` was removed from vcpkg). Saving immediately after install means a later Build failure does not discard an 8–12 min OpenBLAS/LAPACK build. First cold Windows run still compiles ports; later runs restore binaries (PR caches are branch-scoped until `main` has a successful save). Local sketch (Developer Command Prompt + oneAPI `ifx` on `PATH`):

```bat
vcpkg install openblas:x64-windows lapack-reference:x64-windows
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CXX_COMPILER=cl -DCMAKE_Fortran_COMPILER=ifx ^
  -DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake ^
  -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build
build\gp.exe -h
```

  Platform define is `_WIN32`. vcpkg’s `openblas` port is BLAS-only (`NOFORTRAN`); install `lapack-reference` for Fortran-ABI LAPACK (`dpotrf_` / `dsyev_`). Historical CLAPACK/`blaswrap.h` is opt-in via `-DGPC_USE_CLAPACK` (off by default; header not in tree).
- **Python packaging:** from `python/`, `pip install -e ".[test]"` uses scikit-build-core against the repo-root CMake (`GPC_BUILD_PYTHON`). Day-to-day façade work can still use `python/Makefile` + root `libgp`. User install and API: [`python/README.md`](../python/README.md); façade design compression: [python-facade.md](./python-facade.md) ([CIP-001D](../cip/cip001D.md) / [CIP-002F](../cip/cip002F.md)). **Binary wheels** ([CIP-002C](../cip/cip002C.md) Unix; [CIP-0055](../cip/cip0055.md) Windows — both **Closed**): path-triggered [`wheels.yml`](../.github/workflows/wheels.yml) — cibuildwheel manylinux + `macos-15` + `windows-2022`; Linux `auditwheel` / macOS `delocate` / Windows `delvewheel`; pytest + `check_native_deps.py`. **Publish:** [`publish-wheels.yml`](../.github/workflows/publish-wheels.yml) builds the same three platforms then merges into `gpc-wheels` (artifacts-only / TestPyPI / PyPI via Trusted Publisher; distribution name **`GPyc`**, import **`gpc`**). Prefer `OPENBLAS_NUM_THREADS=1`. CMake CI hard Compile gate is [CIP-0021](../cip/cip0021.md) Phase 2 (out of scope for [CIP-0020](../cip/cip0020.md)).
- **Optional CTest:** `cmake -B build -DGPC_BUILD_TESTS=ON -DGPC_USE_MATIO=ON -DGPC_CHECKS=2 -DCMAKE_PREFIX_PATH="…openblas;…libmatio" && cmake --build build && ctest --test-dir build`. [`cmake/GpcTests.cmake`](../cmake/GpcTests.cmake) is still a **subset** of `make run-matio-tests` (delta below). Under the CIP-0021 Phase 2 waiver, that gap does **not** block hard-failing CMake Compile smoke; **makefile Reference stays the merge hard gate** for numeric verification. CMake CI: [`cmake-ci.yml`](../.github/workflows/cmake-ci.yml) (hard Compile; soft CTest step).
- Legacy fragments (`make.cygwin`, `make.fc6`, `make.macports`, `make.ubuntu`, `make.atlas`) and the archived 2020 stub `CMakeLists.txt.archive-2020` live under [`make/legacy/`](../make/legacy/); they are not CI targets.
- Maintainer diagnostics / fixture stampers (`diag*`, `genTest*`) live under [`tools/`](../tools/); binaries still build to the repo root.
- Tutorial PNG plots used by the README live under [`docs/images/`](images/).
- **Linux default links OpenBLAS** (`-lopenblas`; install `libopenblas-dev`). Bare `make` is `-O2 -g` with cheap checks `GPC_CHECKS=1` ([CIP-002D](../cip/cip002D.md); revises CIP-0013 bare-`make`). `make RELEASE=1` is `-O2 -DNDEBUG` with `GPC_CHECKS=0`. Exhaustive checks: `make CHECKS=full` (`GPC_CHECKS=2`); reference / coverage CI use that.
- Blessed macOS path: Homebrew `gcc` / `gfortran` (newest `g++-N` / `gfortran-N`), OpenBLAS, optional `libmatio`. Same `RELEASE=1` / `CHECKS=full` switches.
- Language floor is **C++17** (`-std=c++17`). Dynamic exception specifications were removed so the pin is no longer C++14 ([CIP-0002](../cip/cip0002.md)).
- Timing harness: `make RELEASE=1 bench` then `./benchGPc --kind ftc|dtcvar|fitc …` (set `OPENBLAS_NUM_THREADS=1` for the q=2 protocol).
- GPy compare + LL gate: `OPENBLAS_NUM_THREADS=1 python bench/run_bench.py` (writes `bench.csv`; withholds timings when likelihoods disagree).
- **AddressSanitizer / LeakSanitizer merge gate** ([CIP-0064](../cip/cip0064.md)): `make USE_MATIO=1 SANITIZE=address …` (Tier A/B lists in [`cip/cip0064/gate-binaries.md`](../cip/cip0064/gate-binaries.md)). Adds `-fsanitize=$(SANITIZE)` to compile and link; default build unchanged. Hard CI: [`.github/workflows/asan-tests.yml`](../.github/workflows/asan-tests.yml) jobs `asan-tier-a` and `asan-tier-b` (definite leaks / ASan errors fail the job), `asan-tier-c` (the `svgp`, `deepgp` and `bgplvm` smoke scripts) and `asan-python` (`python/scripts/check_leaks.py`, which creates and discards every `gpc` model class repeatedly; on macOS it runs on an ordinary build with the system `leaks` tool). Linux is the LSan source of truth (`LSAN_OPTIONS=suppressions=tools/lsan.supp`); macOS local smoke should use `ASAN_OPTIONS=detect_leaks=0`. Soft Valgrind memcheck (weekly / `workflow_dispatch`): [`.github/workflows/memcheck-tests.yml`](../.github/workflows/memcheck-tests.yml) with `tools/valgrind.supp` (`--errors-for-leak-kinds=definite` only).

## Optional OpenMP (CIP-0025 Track 2)

Stationary workspace fills (`fillSymWorkspace` / `fillRectWorkspace`) accept an optional `#pragma omp parallel for` over disjoint row writes. The default build **does not** require OpenMP; CI and the REQ-0007 bench protocol remain single-threaded.

```bash
# Linux (libgomp ships with GCC):
make GPC_OPENMP=1 testKern && ./testKern

# macOS Homebrew GCC (gcc formula includes libgomp):
make GPC_OPENMP=1 testKern && ./testKern

# CMake:
cmake -B build -DGPC_OPENMP=ON && cmake --build build
```

**Nesting policy**: when `GPC_OPENMP=1`, set `OPENBLAS_NUM_THREADS=1` (or the vendor equivalent `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`) to avoid oversubscribing CPU cores. The CIP-0025 Track 1 GEMM distances delegate to multi-threaded BLAS; running both simultaneously without pinning can hurt performance:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=$(nproc)   # or a measured value
./testKern
```

The REQ-0007 documented one-thread bench protocol (`OPENBLAS_NUM_THREADS=1`, OpenMP off) remains the acceptance bar. Multi-thread measurements (P7) are recorded in [CIP-0025](../cip/cip0025.md) (2026-11-18 table): BLAS threads help most on GEMM-distance workloads (\(q \ge 8\)); OpenMP alone is a small VarDTC win; nesting is not clearly better — prefer `OPENBLAS_NUM_THREADS=1` with OpenMP unless re-measured. Raw TSV: [`bench/p7_results/p7_large.tsv`](../bench/p7_results/p7_large.tsv).

### REQ-0007 honest rebench (2026-11-22) + CIP-0056 default

Cache-busting protocol (`setOptParams` + param perturb every timed step),
`RELEASE=1`, `OPENBLAS_NUM_THREADS=1`. Narrative:
[`bench/cip0013_close/README.md`](../bench/cip0013_close/README.md);
CIP-0056 decision: [`bench/cip0056_close/README.md`](../bench/cip0056_close/README.md).

| kind | N | M | mode | GPc/GPy | ≤1.3× |
|------|--:|--:|------|--------:|:-----:|
| ftc | 1000–4000 | – | — | 0.67–0.91 | n/a (ahead) |
| dtcvar / fitc | 10k | 200 | **`stable` (shipped default)** | **0.72 / 0.96** | **yes** |
| dtcvar / fitc | 2k–10k | 50–200 | `lq` (opt-in) | 1.11–2.41 | mostly no |

FTC N=4k/N=2k ≈ 6.6 (cache-reuse tripwire ≥ ~5). [CIP-0056](../cip/cip0056.md)
ships `sparse_linalg=stable` as the default so the REQ-0007 sparse bar holds;
LQ remains available for Seeger-path experiments. [CIP-0013](../cip/cip0013.md)
remains Closed for harness + P1–P5.

Historical withdrawn 2026-11-21 cache-hit table:
[`2026-11-21_q2_rebench.csv`](../bench/cip0013_close/2026-11-21_q2_rebench.csv).

## Reference verification without MATLAB

Full MATLAB/`mex` is not assumed in CI. Numeric `.mat` fixtures under `matfiles/` load via **libmatio** when built with `USE_MATIO=1` (`_NDLMATIO`).

- Gate: `make USE_MATIO=1 matio-tests` then `make run-matio-tests`.
- Optimiser unit gate (no `.mat` fixtures): `make testOptimisable && ./testOptimisable` — also run from `run-matio-tests` ([CIP-0010](../cip/cip0010.md)).
- `CGp` synthetic surface gate: `make testCGp && ./testCGp` — prediction, scale learning, `optimiseX`, StableFactor, expect-throw stubs ([CIP-0011](../cip/cip0011.md)); also in `run-matio-tests`.
- Object-level MATLAB I/O (kernel/noise/model structs) remains behind `_NDLMATLAB`.
- Retiring MATLAB bridges entirely is [REQ-0003](../requirements/req0003_matlab-bridge-retirement.md) (deferred).

## GitHub Actions

[CIP-002E](../cip/cip002E.md) tiers when workflows run (Coverage row amended by [CIP-0039](../cip/cip0039.md)). Hard merge gates stay Compile + Reference; Wheels stay path-triggered.

| Tier | Workflows | When |
| --- | --- | --- |
| **1 — Hard** | Compile; Reference tests | Every PR / push to `main`, with `paths-ignore` for pure governance (`docs/**`, `cip/**`, `backlog/**`, …) |
| **2 — Path** | Numerical stability; Bench timing; Bench precision; Coverage; Wheels; gp-scuderia parity | Source / packaging / coverage globs + `workflow_dispatch`; Coverage also always on `push` to `main` |
| **3 — Main / dispatch** | *(Coverage shared with tier 2)* | Unrestricted `push` to `main` soak + `workflow_dispatch` |
| **4 — Release / dispatch** | Publish wheels | Unchanged |

| Workflow | Role |
| --- | --- |
| **Compile** | Ubuntu + macOS hard gate (make): build `gp` / `ivm` / `gplvm` / `bgplvm` / `ppa`, help smoke. Soft: Windows MSVC CMake ([CIP-002B](../cip/cip002B.md)) |
| **Reference tests** | Ubuntu + macOS hard gate: matio suite (`CHECKS=full`), including hub drivers folded by [CIP-0054](../cip/cip0054.md) (`testSparsePpa` / `testSvgp` / `testDeepGp` / `testPpa` / `testSvgpBlock` / `testSviBayesGplvm`) |
| **CMake CI** | Hard **Compile** smoke ([CIP-0021](../cip/cip0021.md) Phase 2); soft **CTest** step (waiver 2026-12-07). Makefile **Reference** stays the authoritative numeric hard gate |
| **Coverage** | Ubuntu only (tier 2 path + main/dispatch): `COVERAGE=1`, lcov, Codecov upload; CIP-0054 hub floors (`scripts/hub_coverage_thresholds.txt`, via `check_hub_coverage.sh`) including CIP-0011 **`CGp.cpp` ≥ 95%** |
| **Wheels** | Tier 2 (hard check): cibuildwheel manylinux + macos-15 + windows-2022; auditwheel/delocate/delvewheel; pytest + native-dep check ([CIP-002C](../cip/cip002C.md) / [CIP-0055](../cip/cip0055.md) Closed) |
| **Release validation** | Soft ([CIP-0060](../cip/cip0060.md)): `python/release_validation` (`-m release`) + `check_capability_matrix.py`; optional on repaired wheels |
| **gp-scuderia parity** | Tier 2 ([CIP-0066](../cip/cip0066.md)): installs GPyc from the tree and compares it with stored GPy 1.16.0 numbers using a pinned `gp-scuderia` |
| **Publish wheels** | Tier 4: build Linux/macOS/Windows wheels; optional TestPyPI or PyPI (OIDC Trusted Publisher); Release attaches `.whl` assets |
| **Bench timing** | Soft (tier 2): `RELEASE=1` fixed cases; artifact + warn-only self-baseline vs main ([CIP-002D](../cip/cip002D.md) QW8) |
| **Bench precision** | Tier 2 ([CIP-0068](../cip/cip0068.md)): `make RELEASE=1 bench-precision` runs chosen BLAS and LAPACK calls in single precision inside a benchmark; the library stays in double. The accuracy job is hard: it fails if a double-precision bound or gradient loses accuracy. Speed only warns. `CSvgp` training runs on `workflow_dispatch`. See [`bench/precision/README.md`](../bench/precision/README.md) |
| **Elemcount** | Hard ([CIP-005B](../cip/cip005B.md)): callgrind counts of `CMatrix::getVal`/`setVal`/`addVal` calls made outside `CMatrix` during one optimiser step, at two data sizes per case. `gate_pairs.py` fails the job if a count grows with \(N\), \(M\) or minibatch size on any pair in `cip/cip005B/evidence/pairs-ci.txt` |

### Element-access rule (CIP-005B)

Outside `CMatrix`, code on a per-evaluation path does no element access whose count grows with data size. On the CPU `getVal`/`setVal` are cheap, but on a device-resident backend each one would be a host↔device transfer, so the rule keeps every GPU option in [REQ-0016](../requirements/req0016_gpu-training-decision.md) open. Kernels supply bulk `compute` / `getGradParams` / `getGradX`, sparse and variational glue uses `CMatrix` operations, and parameters live in a contiguous `paramBlock`.

`make elemcount-ci` reproduces the gate locally, including the size-pair check in `gate_pairs.py`; `make elemcount` runs the full `cases.txt` baseline without the gate. Both build `benchGPc` at `-O0 -g` so nothing inlines, and runs each case with `--reps 1` and `--reps 3` under callgrind. Half the difference is the count for one step with setup removed. Calls from `CMatrix.{h,cpp}` itself are excluded. When adding a per-evaluation path (a new kernel, approximation or likelihood), add a size pair to `pairs-ci.txt`. The harness and baseline are in `cip/cip005B/evidence/`.

### CIP-0021 CTest delta (vs `make run-matio-tests`)

Present in makefile matio gate but **not** yet in [`cmake/GpcTests.cmake`](../cmake/GpcTests.cmake): e.g. `testMltools`, `testIvm`, `testNoiseBatched`, `testNoiseInLikelihood`, `testNoiseBlock`, `testRobustMax`, `testSoftmax`, `testSkewNoise`, `testLikelihoodZoo`, `testCip0027Perf`, `testIvmSoftener`, `testEp`, `testEpBlock`, `testSimKern`, `testLfmKern`, `testGpyPhase1–6Kern`, `testWnHankel`, `testClctrl`, `testRelu`, `testConv*`, `testInducingPatches`, `testMean*`, `testSvgpMean`, `testInterchange`, and other post-0020 additions.

**Waiver (2026-12-07):** this list is a **maintenance backlog**, not a Phase 2 blocker. Phase 2 hard-fails CMake Compile (CLI smoke) while makefile Reference remains authoritative; CTest stays soft until the set accumulates. Prefer adding `gpc_add_test` when a Closed CIP adds a `matio-tests` driver (same habit as [Closed-CIP Coverage wiring](#closed-cip-coverage-wiring-cip-0054-phase-3)). Full text: [CIP-0021 Phase 2 waiver](../cip/cip0021.md#phase-2-waiver-2026-12-07).

Coverage stays on Ubuntu (gcov/lcov path). `codecov.yml` ignores `test*.cpp` (and local fixture helpers) so patch coverage tracks library code. `testGp` exercises `CGp` approximation arms (FTC–PITC) under matio; `testCGp` fills prediction / throw / inducing gaps; hub drivers in `matio-tests` hit `CSparsePpa` / `CSvgp` / `CDeepGp` / `CPpa` / SVI BGPLVM ([CIP-0054](../cip/cip0054.md)); Coverage also runs `run-bgplvm-smoke`, `run-deepgp-smoke`, and `run-svgp-smoke` for CLI objects. Whole-project `lcov --summary` is printed as a soft signal (not a hard fail). Per-file hub floors live in [`scripts/hub_coverage_thresholds.txt`](../scripts/hub_coverage_thresholds.txt) and are enforced by [`scripts/check_hub_coverage.sh`](../scripts/check_hub_coverage.sh). Configure repository secret `CODECOV_TOKEN` for authenticated uploads.

### Regenerating hub coverage / the `CGp.cpp` miss list

```bash
make USE_MATIO=1 COVERAGE=1 matio-tests bgplvm deepgp svgp \
  && make run-matio-tests \
  && make run-bgplvm-smoke run-deepgp-smoke run-svgp-smoke
# On macOS Homebrew GCC, pass matching gcov: lcov --gcov-tool gcov-16 …
lcov --ignore-errors inconsistent,empty --capture --directory . -o coverage.info
lcov --ignore-errors unused --remove coverage.info '/usr/*' '*/test*.cpp' \
  '*/tools/diagDtcvar.cpp' '*/tools/genTestGpDtcvar.cpp' -o coverage.info
./scripts/check_hub_coverage.sh coverage.info
# CGp-only (CIP-0011):
CGP_COVERAGE_THRESHOLD=95 ./scripts/check_cgp_coverage.sh coverage.info
```

Raise the `CGp.cpp` gate toward 98% once remaining intentional misses (jitter warnings, rare equals arms, `_NDLMATLAB`) are classified in [CIP-0011](../cip/cip0011.md) Appendix A. Adjust other hub floors in `hub_coverage_thresholds.txt` from measured Coverage baselines (with a small safety margin), not vanity targets.

### Closed-CIP Coverage wiring (CIP-0054 Phase 3)

Before **Closing** a CIP that adds native library `.cpp` / `.h` surface (new model hubs, large inducing/noise/kernel TUs, or CLIs with instrumented objects):

1. **Name the gcov drivers** in the CIP Implementation Status (or a backlog Acceptance Criterion): which `test*` binary or CLI smoke exercises the new code under `COVERAGE=1`.
2. **Wire them into the Coverage run set** if they are not already there — typically `matio-tests` / `run-matio-tests`, plus any `run-*-smoke` for CLI mains. Path-triggered Coverage only helps when the new files are on the allowlist in [`coverage.yml`](../.github/workflows/coverage.yml).
3. **File-gate impact:** if the CIP grows a hub already listed in [`hub_coverage_thresholds.txt`](../scripts/hub_coverage_thresholds.txt), re-measure on Coverage and adjust the floor (baseline − small margin). Do not invent vanity 95% floors for cold hubs.
4. **New lines on PRs:** Codecov **patch** status remains the gate for freshly added library lines once Coverage runs on the PR. Whole-project lcov stays a soft log signal only.
5. **CTest habit ([CIP-0021](../cip/cip0021.md) waiver):** if the CIP adds a `test*` to `matio-tests`, also add `gpc_add_test(...)` in [`cmake/GpcTests.cmake`](../cmake/GpcTests.cmake) when cheap. CTest is not the Reference hard gate yet; this is how the soft subset catches up without a parity CIP.

Skipping steps 1–4 is how instrumented LOC outruns the gcov execution set and dilutes rates while gates stay green — the failure mode [CIP-0054](../cip/cip0054.md) recovered from.

## Ordered categorical missing labels (macOS)

Missing ordered targets are stored as NaN. Casting to `int` before `isnan` is unsafe: on ARM64 `(int)NaN` is `0`, so missing points were scored as category 0. `COrderedNoise` tests `isnan` first. That was a genuine portability bug, not an OpenBLAS mismatch; after the fix, macOS Reference tests are a hard gate ([CIP-0006](../cip/cip0006.md), backlog `2026-11-13_macos-ordered-categorical-noise-mismatch`).
