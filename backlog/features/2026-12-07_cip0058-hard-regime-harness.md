---
id: "2026-12-07_cip0058-hard-regime-harness"
title: "CIP-0058 follow-on: hard-regime ESS vs Laplace/EP rows + SD-scaled gates"
status: "Completed"
priority: "High"
created: "2026-12-07"
last_updated: "2026-12-07"
category: "features"
related_cips: ["0058", "0059"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ess
- laplace
- ep
- verification
- harness
---

# Task: Hard-regime rows and SD-scaled gates for the ESS approx harness

## Description

External long-chain study (`laplaceStudy.cpp`, 12 scenarios × 4 × 100k ESS draws, R-hat ≤ 1.002, MC error ≤ 2.6% of posterior SD) shows the CIP-0058 `testEss` §7 table sits in the **easy** regime. Absolute bands (0.45–0.9) never fail when Laplace is actually wrong.

### Study highlights (fixed θ)

| Finding | Detail |
| --- | --- |
| Separable probit (kern var 25) | Laplace mean up to ~0.9 SD off; class-prob gap ~0.17. EP fixes means (~0.045 SD) but still under-vars (~22% low) |
| Log-link low counts | ~0.2 SD latent bias → 10–15% rate error (Poisson / exponential / gamma); high-count Poisson ~exact |
| Variance | Laplace vars almost always too small; worst Student-t outliers (~0.61×) and skew |
| Easy harness rows | Gaps ~0.1; EP matches ESS within MC noise on easy probit |

Caveats: single fixed θ (not fitted); Student-t outliers stayed unimodal under a strong GP prior — classic multimodal Laplace failure not probed.

## Acceptance Criteria

- [x] Add at least: separable probit; low-count Poisson; Student-t with outliers; skew-Gaussian (CapPointDerivs; EP only if `CapCavityMoments`)
- [x] Gate on gap / posterior SD (or gap / MC SE), not only loose absolute MAE bands; keep a sampler-bug ceiling
- [x] CI smoke stays bounded (hard rows may use fewer draws + wider SD-scaled tolerance, or a longer optional target)
- [x] Document the study conclusions in `docs/optimisers.md` (or a short tutorial note) with pointer to metric choice
- [ ] Optional: ship/check in `results.csv` protocol as a maintainer script under `tools/` (not matio-tests)

## Implementation Notes

Prefer extending the `ApproxRow` table in `testEss.cpp` rather than a second binary unless CI time forces a `testEssHard` / overnight target. Skew-Gaussian needs CapPointDerivs for Laplace; EP remains skipped until cavity moments exist.

## Related

- CIP: 0058 (harness), 0059 (Poisson/Student-t EP columns already unlocked)
- External: `laplaceStudy.cpp` / `results.csv` (maintainer study; not in-tree yet)

## Progress Updates

### 2026-12-07 (Complete)

Extended `testEss` §7 with four hard-regime rows and SD/relative gates. Local `./testEss` green (separable probit: Laplace ~0.77 SD mean gap vs EP ~0.08 SD). Docs in `optimisers.md` / `ess_probit.md`. Optional `tools/` study importer left open.

### 2026-12-07 (Accept)

Accepted. Status → In Progress. Branch `cip0058-hard-regime-harness`.

### 2026-12-07

Task created from post-0058/0059 long-chain Laplace vs ESS study.
