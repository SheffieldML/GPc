---
id: "2026-11-29_deep-gp-interchange"
title: "Read models.deep_gp interchange documents in CInterchange"
status: "Completed"
priority: "Medium"
created: "2026-11-29"
last_updated: "2026-11-29"
category: "features"  # features, bugs, documentation, infrastructure
related_cips: ["0008"]  # gp-scuderia CIP-0008 (deep GP benchmark tier); CIP-0035 is the GPc deep GP itself
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- interchange
- deep-gp
- gp-scuderia
---

# Task: Read models.deep_gp interchange documents in CInterchange

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).

## Description

gp-scuderia CIP-0008 adds a `models.deep_gp` wire type (inference `vi`, whitened q(u), explicit fixed mean maps, Gaussian final likelihood). GPc's interchange reader (`CInterchange`) only builds sparse and full GPs, and the existing `gpc.DeepGP` binding cannot set inducing points, variational parameters, mean maps or frozen noise. This task adds a deep branch to `CInterchange` so a wire document builds a `CDeepGp` exactly as specified, and exposes it to Python through `gpc.interchange.from_wire`.

## Acceptance Criteria

- [x] `CDeepGp::setMeanMap(ell, W)` sets a fixed mean map and refreshes the layer inputs
- [x] `models.deep_gp` documents build a `CDeepGp`: per-layer kernels, inducing points, whitened q(u), mean maps, Gaussian likelihood, Monte Carlo settings
- [x] Hidden kernel variances match the document (the constructor's chi/(L-1) rescaling is undone)
- [x] Refusals: non-Gaussian likelihood, `whiten: false`, non-zero final-layer mean map, white kernels in deep layers, non-square hidden layers
- [x] One-layer documents agree with the sparse whitened bound (CIP-0008 check `deep_one_layer_is_sparse`)
- [x] Python: `gpc.interchange.from_wire` returns a deep model with `objective`, `predict`, `is_laplace`, `set_frozen_eps`. `predict_latent` is not provided: a deep model is not Laplace, so `reference()` never calls it.
- [x] `python/tests/test_interchange.py` extended with deep documents; full `python/tests` suite passes (147 passed, 2 skipped)

## Implementation Notes

- The reader lives in `CInterchange.cpp` (reuses `buildKernelTree` and the JSON helpers); the public surface is a new `CInterchangeDeep` class declared in `CInterchange.h`.
- `CDeepGp`'s constructor overwrites hidden kernel variances (`initKernVariances`) and draws random inducing points, so the reader snapshots kernel parameters before construction, then restores them and sets Z, q(u) and mean maps through the setters.
- `CSvgp::setWhitenedQ` takes covariances; `q_chol` is converted with S = L L^T.
- The final-layer mean map is never applied by `CDeepGp::objectiveGradBatch`, so a non-zero one is refused rather than ignored.

## Related

- CIP: gp-scuderia `cip/cip0008.md` (`deep_gp` wire format and checks)
- PRs: [GPc #171](https://github.com/SheffieldML/GPc/pull/171)
- Documentation: `CDeepGp.h`, `CSvgp.h`

## Progress Updates

### 2026-11-29

Task created with In Progress status. Branch `cip0008-deep-interchange` stacked on `cip0016-interchange-adapter`.

Implemented the deep reader (`CInterchangeDeep`), `CDeepGp::setMeanMap`, the `_gpc.InterchangeDeepModel` binding, and the `from_wire` dispatch. One-layer documents match the collapsed Titsias bound to 1e-6. Added tests for the predictive, refusals, kernel-parameter survival and frozen eps.

The full Python suite segfaulted in `test_gplvm_facade.py` on this tree. The cause was stale `python/src/*.o` objects, not these changes. `make -C python clean` and a rebuild fixed it.

Status set to Completed. PR opened: [GPc #171](https://github.com/SheffieldML/GPc/pull/171).
