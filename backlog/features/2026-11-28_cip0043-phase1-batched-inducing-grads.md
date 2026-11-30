---
id: "2026-11-28_cip0043-phase1-batched-inducing-grads"
title: "CIP-0043 Phase 1: batched inducingGradX / inducingGradZ for ReLU kernels"
status: "Completed"
priority: "High"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0043", "003F"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0043-phase0-relu-kernel"]
tags:
- backlog
- kernel
- relu
- performance
---

# Task: CIP-0043 Phase 1 — batched inducing gradients

## Description

Override `inducingGradX` and `inducingGradZ` for `CReluKern` and `CReluardKern` in GEMM form, with the cached \(K_{uf}\) overload, following `mlpFirstArgGrad` and `mlpInducingGradZ`.

## Acceptance Criteria

- [x] Both kernels added to `testInducingGradZ`; batched result matches the base-class `getGradX` loop at 1e-12, with and without cached \(K_{uf}\).
- [x] `inducingGradZ` includes the \(K_{uf}\), symmetric \(K_{uu}\) and diagonal terms.
- [x] `testInducingGradZ` and `testSvgp` pass.

## Related

- CIP: 0043, 003F

## Progress Updates

### 2026-11-28

Task created, Proposed (blocked on Phase 0).

### 2026-11-28

Implemented on branch `cip0043-relu-kernel`. `reluFirstArgGrad` (one GEMM for the Gram matrix, one for T1 B, with T1 = G (.) (pi - theta) and a per-row sin-theta term) is shared by `inducingGradX` and `inducingGradZ` for `CReluKern` and `CReluardKern`. `testInducingGradZ` now has 512 ReLU checks against the base-class loop at 1e-12 (with and without cached K_uf, plus coincident-point, reflected-point and small-bias variants where theta is 0 or near pi). A deliberate error in the row term fails all 512, confirming the override is the code under test. `testInducingGradZ` (1292 ok), `testRelu` (99 ok) and `testSvgp` pass. Cached K_uf and K_uu arguments are accepted and unused, as for the MLP kernels.
