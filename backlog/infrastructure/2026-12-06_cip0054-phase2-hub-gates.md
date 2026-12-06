---
id: "2026-12-06_cip0054-phase2-hub-gates"
title: "CIP-0054 Phase 2: tiered hub file coverage gates"
status: "Completed"
priority: "High"
created: "2026-12-06"
last_updated: "2026-12-06"
category: "infrastructure"
related_cips: ["0054", "0011"]
owner: "Neil Lawrence"
dependencies: ["2026-12-04_cip0054-phase1-gcov-parity", "2026-12-04_restore-cgp-coverage-95"]
tags:
- backlog
- coverage
- ci
- cip0054
---

# Task: CIP-0054 Phase 2 — tiered hub file coverage gates

## Description

After Phase 0/1 restored gcov parity and the CIP-0011 `CGp.cpp` ≥95% hard gate (#218), capture baseline line rates for the other hubs and enforce floors so they cannot silently regress while `CGp` stays green.

Hubs: `CSvgp.cpp`, `CDeepGp.cpp`, `CSparsePpa.cpp`, `CPpa.cpp` (plus keep `CGp.cpp` ≥95%).

## Acceptance Criteria

- [x] Baseline LH/LF recorded for each hub under the Coverage run set (matio-tests + CLI smokes)
- [x] Multi-file coverage checker (generalise or sibling to `scripts/check_cgp_coverage.sh`) with per-file floors from those baselines
- [x] Wired into `.github/workflows/coverage.yml`; `CGp.cpp` remains ≥95%
- [x] Soft whole-project `lcov --summary` remains in the job log (not a hard fail)
- [x] CIP-0054 Phase 2 Implementation Status ticked; docs note the hub floors
- [x] Ubuntu Coverage green on the Phase 2 PR (#219)

## Implementation Notes

- Floors are **measured baselines with a small safety margin**, not vanity 95% on every file.
- Prefer one script that takes a threshold map (env file or args) over N copy-pasted checkers.
- Do not introduce a whole-project hard fail (CIP-0054 non-goal).

## Related

- CIP: 0054, 0011
- Sibling: `2026-12-04_restore-cgp-coverage-95` (Completed via #218)
- Workflow: `.github/workflows/coverage.yml`

## Progress Updates

### 2026-12-06
Task created; branch `cip0054-phase2-hub-gates` from `main` (#218). Measuring hub baselines.

### 2026-12-06 (later)
Baselines from Ubuntu Coverage on #218: CGp 95.8%, CSvgp 85.6%, CDeepGp 83.0%, CSparsePpa 86.5%, CPpa 58.8%. Floors in `hub_coverage_thresholds.txt` (95/84/81/84/55). Added `check_hub_coverage.sh` and wired Coverage Enforce step.

### 2026-12-06 (closed)
[PR #219](https://github.com/SheffieldML/GPc/pull/219) merged; Coverage green with hub gates. Marked **Completed**.
