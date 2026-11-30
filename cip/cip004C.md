---
author: "Neil Lawrence"
created: "2026-11-30"
id: "004C"
last_updated: "2026-11-30"
status: "Proposed"
compressed: false
related_requirements: ["000E", "0009", "000F", "0015"]
related_cips: ["001D", "001E", "0032", "004A"]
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
- [ ] Accepted - Approved, ready to start work
- [ ] In Progress - Actively being implemented
- [ ] Implemented - Work complete, awaiting verification
- [ ] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

GPc's C++ core already implements SVGP (`CSvgp`), heteroscedastic white noise (`CWhiteHeteroscedasticKern` from [CIP-004A](./cip004A.md) Phase 1), and sparse classification, yet users porting GPy scripts hit immediate naming and ergonomics mismatches:

1. `model.optimize_restarts(num_restarts=10, robust=True, ...)` is a staple of GPy tutorials and notebooks but is missing from `gpc.models.*`.
2. GPy exposes `SVGP`, `GPHeteroscedasticRegression`, `SparseGPHeteroscedasticRegression`, and `SparseGPClassification` as distinct classes under `GPy.models`, whereas GPc currently folds them into `SparseGPRegression` or requires manual kernel assembly.

This CIP adds `optimize_restarts` to all optimisable `gpc.models` classes and exposes thin GPy-aligned model classes in `gpc.models` backed by the existing C++ core.

## Motivation

- **Interoperate With the GP Ecosystem**: Users porting GPy scripts should not have to rewrite boilerplate restart loops or remember GPc-specific constructor flags for standard GPy model names.
- **Flexibility Without a Performance Tax**: Randomised restarts and thin model subclasses live at the Python façade boundary; all likelihood, gradient, and optimisation work stays in C++/LAPACK.
- **Compose Through Interfaces**: Every new model class delegates to existing `CGp` / `CSvgp` / `CKern` / `CNoise` C++ contracts rather than duplicating solver logic.

## Detailed Description

### 1. `optimize_restarts` on `gpc.models.*`

Add a shared mixin or helper method on `GPRegression`, `SparseGPRegression`, `GPClassification`, `GPCoregionalizedRegression`, `GPLVM`, `BayesianGPLVM`, `MRD`, and `DeepGP`:

```python
model.optimize_restarts(
    num_restarts=10,
    robust=False,
    verbose=True,
    iters=100,
    seed=None,
    callback=None,
)
```

- Preserves the best parameter vector (lowest objective / highest log-likelihood) across `num_restarts` runs.
- First run starts from the current parameter values; subsequent runs draw perturbed free parameters (respecting fixed parameters and transforms) using a seeded NumPy RNG.
- When `robust=True`, catches `GpcError` / numerical failures during a restart and continues to the next restart, raising only if all restarts fail.
- Returns a lightweight summary list (matching GPy's `optimization_runs` / best-objective inspection).

### 2. GPy-Aligned Model Classes in `gpc.models`

| GPy class | GPc backing | Notes |
|-----------|-------------|-------|
| `SVGP` | `CSvgp` (via `SparseGPRegression` / `_SVGP`) | Accepts `X`, `Y`, `Z`, `kernel`, `likelihood`, `batchsize` matching GPy's `GPy.models.SVGP` signature |
| `GPHeteroscedasticRegression` | `GPRegression` + `WhiteHeteroscedastic` | Per-datum noise variance vector exposed via `likelihood` / `white_hetero` path |
| `SparseGPHeteroscedasticRegression` | `SparseGPRegression` + `WhiteHeteroscedastic` | Sparse counterpart with `Z` / `num_inducing` |
| `SparseGPClassification` | `SparseGPRegression` / `CSvgp` + `Bernoulli` | Sparse binary classification with Laplace / EP / SVGP inference |

All four classes are re-exported in `gpc.models.__all__` and `gpc.__all__` with `paramz`-style `str`/`repr`/`_repr_html_` display.

## Implementation Plan

1. **Phase 1 — `optimize_restarts`**: Implement shared restart helper (free-parameter perturbation, best-state restore, `robust=True` handling, deterministic `seed`) and attach to all `gpc.models.*` classes.
2. **Phase 2 — `SVGP` & `SparseGPClassification`**: Add thin GPy-signature classes in `python/gpc/models.py` backed by existing C++ bindings.
3. **Phase 3 — `GPHeteroscedasticRegression` & `SparseGPHeteroscedasticRegression`**: Wire `WhiteHeteroscedastic` into GPy-shaped regression constructors and verify predictions and gradients against GPy `v1.16.0rc2`.

## Backward Compatibility

- Purely additive; no existing `gpc.models` constructor or method changes signature or behaviour.

## Testing Strategy

- Unit tests in `python/tests/test_cip004c_gpy_models.py` verifying:
  - `optimize_restarts` improves or matches single-run objective, restores the best state, respects `fix`ed parameters, and survives injected failures under `robust=True`.
  - `SVGP`, `GPHeteroscedasticRegression`, `SparseGPHeteroscedasticRegression`, and `SparseGPClassification` match GPy `v1.16.0rc2` objectives and predictions within `ndlutil::MATCHTOL`.

## Related Requirements

- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)
- [REQ-0009](../requirements/req0009_gpy-tutorial-parity-native.md)
- [REQ-000F](../requirements/req000F_interceptable-optimiser-model-display.md)
- [REQ-0015](../requirements/req0015_stochastic-variational-sparse-gp.md)

## Implementation Status

- [ ] Phase 1: `optimize_restarts` on `gpc.models.*`
- [ ] Phase 2: `SVGP` and `SparseGPClassification`
- [ ] Phase 3: `GPHeteroscedasticRegression` and `SparseGPHeteroscedasticRegression`

## References

- GPy `v1.16.0rc2`: `GPy/core/model.py` (`optimize_restarts`), `GPy/models/svgp.py`, `GPy/models/gp_heteroscedastic_regression.py`, `GPy/models/sparse_gp_classification.py`
- [CIP-001D](./cip001D.md) — Python façade
- [CIP-004A](./cip004A.md) — GPy 1.16rc covariance parity (`WhiteHeteroscedastic`)
