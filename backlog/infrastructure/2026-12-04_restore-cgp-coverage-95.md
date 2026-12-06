---
id: "2026-12-04_restore-cgp-coverage-95"
title: "Restore CIP-0011 CGp.cpp ≥ 95% Coverage hard gate"
status: "Completed"
priority: "High"
created: "2026-12-04"
last_updated: "2026-12-06"
category: "infrastructure"
related_cips: ["0011", "0039", "0054"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- coverage
- ci
- cgp
---

# Task: Restore CIP-0011 `CGp.cpp` ≥ 95% Coverage hard gate

## Description

[CIP-0039](../../cip/cip0039.md) re-enabled path-triggered Coverage on PRs and fixed a CIP-0045 gcov vanish flake that had been failing Coverage on `main` before the CIP-0011 rate step. With that unblocked, measured `CGp.cpp` line rate is **~87%** (2864 / 3279), below the CIP-0011 **95%** bar. Coverage’s Enforce step is temporarily `continue-on-error` so Codecov still uploads and CIP-0039 can land; this task restores the hard gate.

## Acceptance Criteria

- [x] `CGP_COVERAGE_THRESHOLD=95 ./scripts/check_cgp_coverage.sh coverage.info` passes on Ubuntu Coverage build
- [x] `.github/workflows/coverage.yml` Enforce step removes `continue-on-error`
- [x] `docs/build-and-ci.md` Coverage row again states a hard ≥ 95% gate
- [ ] Miss list / CIP-0011 Appendix A refreshed for remaining intentional misses (optional follow-on; gate restored without a full Appendix rewrite)

## Implementation Notes

- Do not lower the CIP-0011 threshold permanently; add focused `testCGp` / matio drivers (or trim unreachable stubs) until LF/LH clear 95%.
- Reproduce with `make USE_MATIO=1 COVERAGE=1 CHECKS=full matio-tests …` then lcov + `check_cgp_coverage.sh` as in `docs/build-and-ci.md`.

## Related

- CIP: 0011, 0039
- Workflow: `.github/workflows/coverage.yml`

## Progress Updates

### 2026-12-04
Task created after CIP-0039 delivery exposed ~87% on Actions.

### 2026-12-06
Moved to In Progress after #216 merged (Coverage still reports **87.34%** = 2864/3279). CIP-0039 Closed. Working on miss inventory + drivers.

### 2026-12-06 (later)
Added `testPathTiesRawOptAndDescribe` in `testCGp.cpp` (path ties, raw opt params, untied window `describe`, equals arms). Local subset measures **89.07%** (2933/3293); still ~196 lines short of 95%. Gate remains soft.

### 2026-12-06 (restore)
Raised local subset to **95.07%** (3084/3244) via hermite/legacy-ELBO/path drivers plus trim of CIP-001C-dead null-inducing and always-block EP arms. Re-hardened Coverage YAML (`continue-on-error` removed). Awaiting Ubuntu Actions confirmation before closing.

### 2026-12-06 (closed)
[PR #218](https://github.com/SheffieldML/GPc/pull/218) merged to `main` (`52bd84e`); Coverage job green with hard CIP-0011 gate. Marked **Completed**.
