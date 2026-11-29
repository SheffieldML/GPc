---
id: "2026-11-28_cip0043-phase4-surfaces"
title: "CIP-0043 Phase 4: SVI GP-LVM, CLIs, gpc.kern, docs"
status: "Completed"
priority: "Medium"
created: "2026-11-28"
last_updated: "2026-11-29"
category: "features"
related_cips: ["0043", "0030", "0038"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0043-phase3-deepgp"]
tags:
- backlog
- relu
- cli
- python
- docs
---

# Task: CIP-0043 Phase 4 — remaining surfaces

## Description

Add ReLU to the SVI Bayesian GP-LVM kernel switch (`bgplvm.cpp`), with a typed refusal on the collapsed psi path. Add `-k relu` / `-k reluard` to `gp`, `gplvm`, `ivm` and `ppa` and list ReLU alongside MLP in the `-w` / `-b` help. Add `gpc.kern.ReLU` (and ARD), `kernel='relu'` aliases and wrappers in `wrap_gp.cpp`, `wrap_gplvm.cpp`, `wrap_deepgp.cpp`. Update docs.

## Acceptance Criteria

- [x] `testSviBayesGplvm` has a ReLU case; the collapsed path raises a typed error.
- [x] CLI help and parsing accept `relu` / `reluard`; a smoke run per CLI where one exists.
- [x] Python tests beside `python/tests/test_mlp_kernels.py` cover `ReLU`; parameter paths work.
- [x] `docs/deepgp.md`, `docs/numerics.md`, `README.md` and `python/README.md` list the kernel.

## Related

- CIP: 0043, 0030, 0038

## Progress Updates

### 2026-11-28

Task created, Proposed (blocked on Phase 3).

### 2026-11-29

Implemented and tested.

- `bgplvm.cpp`: `relu` and `reluard` for `--inference svi` (`-i true` maps `relu` to `reluard`); the collapsed path refuses with the existing "need psi" message. `testSviBayesGplvm` adds relu points, relu weight-space and reluard weight-space (all FD gates, global relative error under 1e-7) and checks that `psi0/1/2` raise `NotImplementedError` naming the kernel and that a collapsed `CBayesGplvm` raises a typed error.
- `gp`, `gplvm`, `ivm`, `ppa`: `-k relu` (and `reluard`, or `-i true`), with `-w` / `-b` accepted and help text updated. Smoke runs: `gp` (FTC, DTCVAR weight-space and Hermite), `gplvm` (relu, `-i true`), `ivm` (relu, `-i true`), `ppa`, `bgplvm` svi (relu, `-i true`); every run exited 0 and `display` shows `relu.*` (and `inputScale_*` for ARD). The collapsed `bgplvm` run exits with the "need psi" message.
- Python: `gpc.kern.ReLU(d, ARD=...)`; `kernel='relu'` in `GPRegression`, `SparseGPRegression` (points, weight-space, Hermite), `GPLVM`; parts lists accept `relu`/`reluard`. `tests/test_relu_kernels.py` (10 tests) includes an independent numpy oracle and the 0.5 x arc-cosine order-1 pin. Full Python suite: 208 passed, 2 skipped.
- Docs: `README.md`, `python/README.md`, `docs/numerics.md`, `python/docs/gpy_side_by_side.md`. `docs/deepgp.md` was updated in Phase 3 (timing rows still outstanding).
- Fixed (early typed errors): `normalize_kernel_arg` (and C++ `addPartsCompound` / `addPartsLatent`) now reject bare lists of `gpc.kern.Kern` objects with a `TypeError` directing users to `+` / `*`, preventing the segfault; `PyBayesianGPLVM` probes `kern->psi0` at construction so `BayesianGPLVM(kernel='relu')` raises `GpcError` immediately rather than on first `optimize()`.
