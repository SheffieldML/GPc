---
id: "2026-12-14_cip0063-nonlinear-ode-likelihoods"
title: "CIP-0063: Nonlinear ODE likelihoods for GP latent forces"
status: "Completed"
priority: "High"
created: "2026-12-14"
last_updated: "2026-12-14"
category: "features"
related_cips: ["0063", "0062", "0048"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ode
- latent-force
- mcmc
- transcription
- cip0063
---

# Task: CIP-0063 nonlinear ODE latent-force likelihoods

## Description

Implement [CIP-0063](../../cip/cip0063.md) for [REQ-0027](../../requirements/req0027_nonlinear-latent-force-ode-likelihoods.md): stable first-order ODE response, `CTranscriptionModel` on the `CLatentLogLik` seam, alternating control-variable / kinetic sampling, surfaces, and gates O1–O7. CIP-0062 is Closed on main.

## Acceptance Criteria

- [x] Phase 0: `ndlode::firstOrderResponse` Simpson recursion + \(\partial\mathbf x/\partial\boldsymbol\psi\) (O1–O2)
- [x] Phase 1: `CTranscriptionModel` (responses, link, transforms, priors, identifiability; O6 + O3 precursor)
- [x] Phase 2: alternating CV + random-walk kinetic move; `CEss(CLatentLogLik&)` (O3–O5)
- [x] Phase 3: HMC kinetic move via `CHmc` on \(\boldsymbol\psi\mid\mathbf f\)
- [x] Phase 4: Python + `demo_p53` + tutorial (`gp tfode` CLI deferred; data licensing open)
- [ ] Phase 5 (optional): generic `COdeSystem` + RK4 — deferred
- [x] Validate REQ-0027; Close CIP-0063

## Implementation Notes

Start at Phase 0. Prefer a dedicated `testOdeLik` binary. Do not commit p53/LexA fixtures until redistribution rights are confirmed; synthetic data first.

## Related

- CIP: [0063](../../cip/cip0063.md)
- REQ: [0027](../../requirements/req0027_nonlinear-latent-force-ode-likelihoods.md)
- Depends on: CIP-0062 Closed (`CLatentLogLik`, `CControlVar`)

## Progress Updates

### 2026-12-14 (Close)

CIP-0063 Closed; REQ-0027 Implemented; task Completed. Phase 5 / CLI / p53 fixtures left as follow-ons.

### 2026-12-14

Task created Ready after CIP-0063 Accept and REQ-0027 draft.

### 2026-12-14 (Phase 0)

`COde.h` / `COde.cpp` (`ndlode::firstOrderResponse`); `testOdeLik` on makefile + CMake. Status → In Progress.

### 2026-12-14 (Phase 4)

Python `TranscriptionRegulation` / `transcription_mcmc`; `demo_p53`; tutorial. CLI deferred.

### 2026-12-14 (Phase 3)

`TranscriptionKinetic::Hmc` + `adaptKinetic` dual averaging; `CHmc::invalidate` for latent updates.

### 2026-12-14 (Phase 2)

`CEss` seam ctor; `CTranscriptionMcmc` (CV + RW on ψ); O3–O5 in `testOdeLik`.

### 2026-12-14 (Phase 1)

`CTranscriptionModel` + O6 / ψ FD / O3 precursor in `testOdeLik`. Full O3 MC with Phase 2.
