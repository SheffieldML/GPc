---
id: "2026-12-13_cip0062-control-variable-mcmc"
title: "CIP-0062: Control-variable MCMC for dense GP latents"
status: "Completed"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-14"
category: "features"
related_cips: ["0062"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- mcmc
- control-variables
- cip0062
---

# Task: CIP-0062 control-variable MCMC

## Description

Implement [CIP-0062](../../cip/cip0062.md): control-variable Metropolis–Hastings for \(p(\mathbf f\mid\mathbf y,\theta)\) at fixed hyperparameters, the `CLatentLogLik` seam, placement / adaptive \(M\), and surfaces. Serves [REQ-0020](../../requirements/req0020_posterior-samples-of-latent-functions.md) / [REQ-0022](../../requirements/req0022_ess-vs-approx-verification.md); unblocks [CIP-0063](../../cip/cip0063.md).

## Acceptance Criteria

- [x] Phase 0: `CMatrix::pivotedChol` (`dpstrf`) with rank / discarded-trace tests
- [x] Phase 1: `CLatentLogLik` / `CNoiseLatentLogLik` bitwise-equal to `essLogLikelihood`
- [x] Phase 2: `CControlVar` with explicit \(\mathbf X_c\); gates G1–G4
- [x] Phase 3: placement + adaptive \(M\) (burn-in only); gates G5–G6
- [x] Phase 4: `CGp` / Python / CSV / CIP-0058 harness column
- [x] Docs; CIP Close

## Progress Updates

### 2026-12-13
Task created (Ready) after CIP-0062 Accept. Branch: `cip0062-control-variable-mcmc`.

### 2026-12-13 (Phase 0)
`pivotedChol` + `testPivotedChol` landed; status In Progress.

### 2026-12-13 (Phase 1)
`CLatentLogLik` / `CNoiseLatentLogLik`; `testEss` bitwise match across CapPointDerivs zoo.

### 2026-12-13 (Phase 2)
`CControlVar` + `testControlVar` (G1–G4, seed, D>1 refusal).

### 2026-12-13 (Phase 3)
`CControlPlacement` / `placeControlInputs` / `adaptControlInputs`; G5–G6 in `testControlVar`.

### 2026-12-13 (Phase 4)
`CGp::controlVariableSample`; Python façade + CSV; CIP-0058 easy-row CV column; `test_control_var.py`.

### 2026-12-14 (Close)
Docs / tutorial landed; CIP-0062 Closed. Optional Phase 5 (\(D>1\)) deferred.

### 2026-12-14 (CLI follow-up)
`gp cvar` shipped (mirrors `gp ess`).
