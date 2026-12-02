---
id: "2026-12-02_cip0049-phase0-svgp-diagnostics"
title: "CIP-0049 Phase 0: SVGP weight-space K_uu diagnostics (no moves)"
status: "Completed"
priority: "High"
created: "2026-12-02"
last_updated: "2026-12-02"
category: "features"
related_cips: ["0049"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- cip0049
- svgp
- inducing
- diagnostics
---

# Task: CIP-0049 Phase 0 SVGP diagnostics

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Expose K_uu redundancy diagnostics on single-layer weight-space `CSvgp` (via `DeepGP` layers) and run the Phase 0 diagnostic harness on `spgp1d_clean`, `synth_4d_clean`, and planted-duplicate cases with Adam. No moves are applied. Gate: the merge trigger fires in at least two seeds for at least one case.

## Acceptance Criteria

- [x] `DeepGP.layer_redundancy_report` / `layer_window_widths` / `layer_inducing_windows` / `set_layer_window_unit` available for weight-space layers
- [x] `CSvgp::redundancyReport` delegates to weight-space inducing
- [x] Diagnostic harness under `cip/cip0049/experiments/` logs cond, max overlap, width saturation and trigger firing
- [x] Gate: merge trigger fires in ≥2 seeds on ≥1 case (spgp1d_clean / planted / synth_4d_planted; all three seeds)
- [x] Smoke pytest covers the new bindings and planted-duplicate trigger at init

## Implementation Notes

- Single-layer `DeepGP(layers=1, inducing='weightspace', learn_window_widths=True)` is the SVI surface; Python `SVGP` remains a SparseGPRegression alias.
- Planted duplicates overwrite unit 1 as a near-copy of unit 0 via `set_layer_window_unit`.
- Thresholds match CIP-0046: `κ_max=1e5`, `τ_merge=0.95`, check every 40 Adam steps.

## Related

- CIP: 0049
- PRs: (pending)
- Documentation: CIP-0049 Implementation Plan Phase 0

## Progress Updates

### 2026-12-02

Phase 0 complete on `cip0049-svi-merge-moves`. Bindings + harness + pytest; gate PASS (`phase0_log.csv`).
