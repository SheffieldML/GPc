---
id: "2026-11-22_csvgp-kl-grad-from-chol"
title: "CSvgp: KL gradient from stored Cholesky without pdinv"
status: "Completed"
priority: "Medium"
created: "2026-11-22"
last_updated: "2026-12-14"
category: "features"
related_cips: ["0035", "002A", "003F"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- performance
- svgp
- cholesky
---

# Task: KL gradient from stored Cholesky (no per-output `pdinv`)

## Description

[CIP-0035](../../cip/cip0035.md) Phase 0a specifies that in Cholesky mode, KL and its gradient are \(O(M^2)\) per output. The KL *value* already uses the stored factor via `upperCholOfS` (#141). The KL *gradient* in `klQ` / `qParamsGrad` still forms \(S^{-1}\) with `pdinv(cholS)` — one \(M^3\) triangular invert per output per step — then packs Euclidean \((\partial/\partial m,\partial/\partial S)\) into \((\tilde{\mathbf m},L)\).

Compute \(\partial\mathrm{KL}/\partial L\) (and \(\partial\mathrm{KL}/\partial\tilde{\mathbf m}\)) directly from the stored lower factor with triangular solves / rank-1 updates, avoiding `pdinv`.

## Acceptance Criteria

- [x] Cholesky-mode `klQ(..., gQ)` / `qParamsGrad` do not call `pdinv` on \(\tilde S_j\)
- [x] Cost is \(O(M^2)\) (or \(O(M^2)\) triangular work) per output, not a dense invert
- [x] FD agreement on packed \(q\) params unchanged (`testSvgp`)
- [x] DeepGP / SVGP suites green

## Implementation Notes

- \(\mathrm{KL}=\frac12(\mathrm{tr}S+\|m\|^2-M-\log|S|)\); with \(S=LL^\top\), \(\partial/\partial L\) is available from \(L^{-1}\) triangular products without forming \(S^{-1}\) densely if preferred, or via a single `trsm` chain.
- Unmeasured today; expected win scales with \(D_\ell M^3\) on wide hidden layers.
- Delivered as `CSvgp::klGradPackedQ` (explicit factor form: off-diag \(L_{rc}\), diag \(L_{ii}^2-1\)); `klQ` and `qParamsGrad` call it. Remaining `pdinv` in `CSvgp` is natural-gradient mean↔precision conversion, not the KL path.

## Related

- CIP: 0035 Phase 0a design claim; 002A SVGP; 003F item A5
- PR context: out of scope for #142; satisfied under CIP-003F Phase 3

## Progress Updates

### 2026-11-22

Task created from DeepGP timing follow-ups (alongside MLP bulk grads).

### 2026-11-27

Folded into [CIP-003F](../../cip/cip003F.md) as item A5.

### 2026-12-14

Confirmed on `main`: `klGradPackedQ` already implements A5; CIP-003F notes Phase 3 found no further code change needed. Status → Completed.
