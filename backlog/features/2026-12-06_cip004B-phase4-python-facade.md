---
id: "2026-12-06_cip004B-phase4-python-facade"
title: "CIP-004B Phase 4: gpc.kern.sde_* and gpc.models.StateSpace façade"
status: "Completed"
priority: "Medium"
created: "2026-12-06"
last_updated: "2026-12-06"
category: "features"
related_cips: ["004B"]
owner: "Neil Lawrence"
dependencies:
- "2026-12-06_cip004B-phase2-kalman-rts"
- "2026-12-06_cip004B-phase3-composition-approx"
tags:
- backlog
- python
- facade
- gpy
- cip004B
---

# Task: CIP-004B Phase 4 — Python façade and GPy parity

## Description

Wrap all `sde_*` kernels in `gpc.kern` and expose `gpc.models.StateSpace`. Add Python parity tests against GPy `v1.16.0rc2`.

## Acceptance Criteria

- [x] `gpc.kern.sde_*` constructors and `sde()` matrix export match GPy within `ndlutil::MATCHTOL`
- [x] `gpc.models.StateSpace(X, Y, kernel=...)` optimises and predicts
- [x] Log-likelihood / gradient / predict parity tests against GPy `v1.16.0rc2` pass
- [x] OptimiserEvent callbacks + `describe`/`str` façade polish

## Related

- CIP: 004B

## Progress Updates

### 2026-12-06

Task created from accepted CIP-004B.

### 2026-12-06

Initial wrappers shipped (`sde_*`, `StateSpace`, smoke + partial GPy parity). Phase 4 remains open for OptimiserEvent/`describe`, full matrix suite, and StateSpace grad/predict vs GPy.

### 2026-12-06 (continued)

Completed façade polish + widened GPy parity (`test_cip004B_phase4_statespace.py` 29 passed):
- OptimiserEvent callbacks + `messages=` via `_build_callback`
- `describe` / `str` / `_repr_html_`
- `predict` includes observation noise (GPy); `predict_noiseless` for latent
- GPy `sde()` matrices for Exp/Matern32/52/RBF(balance=False)/White/Bias/Brownian/StdPeriodic
- StateSpace LL + natural grads + predict vs GPy
