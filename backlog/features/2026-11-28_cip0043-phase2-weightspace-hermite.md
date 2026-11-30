---
id: "2026-11-28_cip0043-phase2-weightspace-hermite"
title: "CIP-0043 Phase 2: weight-space ridge hooks, compound dispatch"
status: "Completed"
priority: "High"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0043", "0028", "0032", "003D"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0043-phase1-batched-inducing-grads"]
tags:
- backlog
- kernel
- relu
- weight-space
- inducing
---

# Task: CIP-0043 Phase 2 — weight-space ridge windows

## Description

Implement `wsCrossCompute`, `wsGrad{Params,W,X,S}` and `wsRidge*` for ReLU kernels with general \(\Sigma\), sharing `RidgeBulk` and `arccosSoftReLU`. Extend `isWeightSpaceKern` and the compound dispatcher so `relu` / `reluard` plus optional `white` or `bias` work for `--inducing weightspace` and Hermite windows. Add `CKern::supportsRidgeWindows()` (default false) for use in Phase 3.

## Acceptance Criteria

- [x] Ridge \(K_{fu}\) and all five gradients match the per-element reference at 1e-12 (`CKern::setLegacyRidge(true)` path), and match central finite differences (independent oracle).
- [x] With \(\sigma_w=\sigma_b=1\), ridge \(K_{fu}\) matches `CArcCosineKern` order 1 to 1e-12 (same convention, \(B=\sqrt{\text{variance}}\)).
- [x] Hermite quadrature and gradient gates from CIP-003D pass for ReLU (done as Phase 2b: new closed form and degree family, see CIP-0043).
- [ ] ~~Isotropic `wsCross`/`wsGrad*` oracle.~~ Deferred: needs a new finite-\(\Sigma\) derivation; low-d oracle only. Hooks raise `NotImplementedError`.
- [x] `relu + white` compound accepted; `relu + rbf` and two-signal compounds still raise typed errors.
- [x] `supportsRidgeWindows()` true for MLP, MLP-ARD, ArcCosine, ReLU, ReLU-ARD and compounds of one of these (plus optional white); false for rbf, white, and mixed compounds.

## Related

- CIP: 0043, 0028, 0032, 003D

## Progress Updates

### 2026-11-28

Task created, Proposed (blocked on Phase 1).

### 2026-11-28 (completed)

Implemented `reluRidgeKfu` / `reluRidgeGradAll` (GEMM bulk path and per-element reference sharing `reluSoftEval`), `CReluKern`/`CReluardKern::wsRidge*`, `CKern::supportsRidgeWindows()` with overrides, and compound dispatch for `relu`/`reluard`. `testRelu` now has 164 checks, all passing; `testInducingGradZ` still passes. Mutation checks: dropping the \(|\hat x|\) term or \(\partial s\) from the bulk path fails the finite-difference gates (18 checks); dropping the \(|\hat x|\) term from the reference alone fails bulk-versus-reference (6 checks). The ridge \(K_{fu}\) is invariant along the \((w,b,\text{variance})\) flat direction.

### 2026-11-28 (Phase 2b, Hermite)

Not a hook port: ReLU is not odd, so the live degrees are 0, 1 and even, with \(K_{fu}=\sqrt{\sigma^2}C_k|\hat x|\rho^k\). Added `HermiteDegreeFamily` and `CKern::hermiteDegreeFamily()`, a family argument on `CInducingHermite` (`degreeValid`, `degreeList`, capacities, `makeLayout`, audit, stream inference), the ReLU hooks, and updated `CGp`/`CSvgp` to take the family from the kernel. `testInducingHermite` gained the ReLU gates: brute-force 2-D quadrature (2e-11), finite differences, layout and capacity rules, SVGP and GP wiring and a stream round trip; mutation checks (sign of \(C_k\), a dropped gradient term, broken family inference) each fail the intended gates. The MLP Hermite gates and `testRelu` (now with a Hermite refusal check) still pass.
