---
author: "Neil Lawrence"
created: "2026-11-30"
id: "004C"
last_updated: "2026-12-01"
status: "Closed"
compressed: false
related_requirements: ["000E", "0009", "000F", "0015"]
related_cips: ["001D", "001E", "0027", "0032", "004A"]
tags:
- cip
- gpy
- parity
- models
- python
- facade
title: "GPy model aliases and optimize_restarts"
---

# CIP-004C: GPy model aliases and `optimize_restarts`

> CIPs describe HOW to achieve requirements (WHAT). This CIP serves [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md) and [REQ-0009](../requirements/req0009_gpy-tutorial-parity-native.md) by closing the low-friction model-level API gap between `gpc.models` and **GPy `v1.16.0rc2`**.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-01)
- [x] In Progress - Actively being implemented (2026-12-01)
- [x] Implemented - Work complete, awaiting verification (2026-12-01)
- [x] Closed - Verified and complete (2026-12-01, PR #180 merged)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Users porting GPy scripts hit two gaps in `gpc.models`:

1. `model.optimize_restarts(...)` is a staple of GPy tutorials and notebooks and is missing from `gpc.models.*`.
2. Several GPy model classes have no GPc name. Checked against the GPy `v1.16.0rc2` source (`GPy/models/__init__.py`, `GPy/core/svgp.py`):
   - `GPy.core.svgp.SVGP` is a `SparseGP` subclass in `GPy.core`, not `GPy.models`. GPc exposes SVGP only through `SparseGPRegression`.
   - `GPy.models.GPHeteroscedasticRegression` exists. It is built on the `HeteroscedasticGaussian` likelihood with per-datum `output_index` in `Y_metadata`, not on a kernel.
   - `GPy.models.SparseGPClassification` exists (default `Bernoulli` likelihood, default kernel `rbf+white`).
   - `SparseGPHeteroscedasticRegression` **does not exist** in GPy `v1.16.0rc2` and is dropped from this CIP.

This CIP adds `optimize_restarts` to the optimisable `gpc.models` classes and exposes thin GPy-named model classes backed by the existing C++ core.

## Motivation

- **Interoperate With the GP Ecosystem**: Users porting GPy scripts should not rewrite restart loops or learn GPc-specific constructor flags for standard GPy names.
- **Flexibility Without a Performance Tax**: Restarts and thin model classes live at the Python façade boundary; likelihood, gradient and optimisation work stays in C++/LAPACK.
- **Compose Through Interfaces**: Each new class delegates to existing `CGp` / `CSvgp` / `CKern` / `CNoise` contracts rather than duplicating solver logic.

## Detailed Description

### 1. `optimize_restarts` on `gpc.models.*`

GPy `v1.16.0rc2` defines `Model.optimize_restarts(num_restarts=10, robust=False, verbose=True, parallel=False, num_processes=None, **kwargs)` in `GPy/core/model.py`, and `GP.optimize_restarts(num_restarts=10, **kwargs)` in `GPy/core/gp.py`. The GP override calls the paramz restart loop and then calls `self.inference_method.on_optimization_start()`. That refresh matters because paramz restores only `optimizer_array` from the best run, so inference state cached across an optimisation (EP in `alternated` mode, per GPy issue #1109) can belong to the last restart.

GPc should match the signature and keep the refresh step:

```python
model.optimize_restarts(
    num_restarts=10,
    robust=False,
    verbose=True,
    parallel=False,      # GPc: accepted, runs serially in the first delivery
    num_processes=None,  # GPc: accepted, ignored in the first delivery
    **kwargs,            # forwarded to optimize(iters=..., messages=..., callback=...)
)
```

- Run 1 starts from the current parameter values; later runs perturb the free parameters (respecting `fix` and transforms) with a seeded NumPy RNG.
- Keep the best solution by objective and restore it, then re-run any inference-side refresh that `gpc` needs (the GPc equivalent of the EP cache refresh).
- `robust=True` catches `GpcError` and numerical failures per restart, continues, and raises only if every restart fails.
- Return the list of runs, as paramz does.

### 2. GPy-aligned model classes in `gpc.models`

| GPy class (`v1.16.0rc2`) | GPc backing | Notes |
|--------------------------|-------------|-------|
| `GPy.core.svgp.SVGP` | `CSvgp` | Constructor `SVGP(X, Y, Z, kernel, likelihood, mean_function=None, name, Y_metadata=None, batchsize=None, num_latent_functions=None)`. Exposed as `gpc.models.SVGP`, which is a GPc addition relative to `GPy.models` (GPy has it in `GPy.core`). |
| `GPy.models.GPHeteroscedasticRegression` | `GPRegression` + `HeteroscedasticGaussian`-style likelihood-owned noise | Constructor `(X, Y, kernel=None, Y_metadata=None, mean_function=None)`. Noise is per datum, indexed by `Y_metadata['output_index']`. Follows [CIP-0027](./cip0027.md): the likelihood owns observation noise. The kernel-side `WhiteHeteroscedastic` from [CIP-004A](./cip004A.md) Phase 1 is a different mechanism and is not GPy's model path. |
| `GPy.models.SparseGPClassification` | `SparseGPRegression` / `CSvgp` + `Bernoulli` | Constructor `(X, Y, likelihood=Bernoulli, kernel=rbf+white by default, Z, num_inducing, ...)`. |

**Not in this CIP:** `SparseGPHeteroscedasticRegression` (absent from GPy `v1.16.0rc2`) and `SparseGPClassificationUncertainInput` (moved to [CIP-0051](./cip0051.md), since it needs uncertain-input inference).

All classes appear in `gpc.models.__all__` and `gpc.__all__` with `paramz`-style `str`/`repr`/`_repr_html_` display.

## Implementation Plan

1. **Phase 1 — `optimize_restarts`**: Restart helper (free-parameter perturbation, best-state restore, inference refresh, `robust=True`, seeded RNG), attached to all `gpc.models.*` classes.
2. **Phase 2 — `SVGP` and `SparseGPClassification`**: Thin GPy-signature classes in `python/gpc/models.py` over the existing bindings.
3. **Phase 3 — `GPHeteroscedasticRegression`**: GPy-shaped constructor over likelihood-owned per-datum noise, with predictions and gradients checked against GPy `v1.16.0rc2`.

## Backward Compatibility

- Purely additive; no existing `gpc.models` constructor or method changes signature or behaviour.

## Testing Strategy

- `python/tests/test_cip004c_gpy_models.py`:
  - `optimize_restarts` matches or improves the single-run objective, restores the best state, respects `fix`, and survives injected failures under `robust=True`.
  - `SVGP`, `GPHeteroscedasticRegression` and `SparseGPClassification` match GPy `v1.16.0rc2` objectives and predictions within `ndlutil::MATCHTOL` on a shared fixture.

## Related Requirements

- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)
- [REQ-0009](../requirements/req0009_gpy-tutorial-parity-native.md)
- [REQ-000F](../requirements/req000F_interceptable-optimiser-model-display.md)
- [REQ-0015](../requirements/req0015_stochastic-variational-sparse-gp.md)

## Implementation Status

- [x] Phase 1: `optimize_restarts` on `gpc.models.*`
- [x] Phase 2: `SVGP` and `SparseGPClassification`
- [x] Phase 3: `GPHeteroscedasticRegression`

## References

- GPy `v1.16.0rc2`: `GPy/core/model.py` (`optimize_restarts`), `GPy/core/gp.py` (GP override and inference refresh), `GPy/core/svgp.py`, `GPy/models/gp_heteroscedastic_regression.py`, `GPy/models/sparse_gp_classification.py`
- [CIP-001D](./cip001D.md) — Python façade
- [CIP-0027](./cip0027.md) — Likelihood-owned observation noise
- [CIP-004A](./cip004A.md) — GPy 1.16rc covariance parity
