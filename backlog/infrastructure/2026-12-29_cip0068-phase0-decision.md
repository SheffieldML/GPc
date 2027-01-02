---
id: "2026-12-29_cip0068-phase0-decision"
title: "CIP-0068: apply the Phase 0 decision rules"
status: "Completed"
priority: "High"
created: "2026-12-29"
last_updated: "2027-01-01"
category: "infrastructure"
related_cips: ["0068"]
owner: "Neil Lawrence"
dependencies: ["2026-12-29_cip0068-phase0-speed-job", "2026-12-29_cip0068-phase0-accuracy-job", "2026-12-29_cip0068-phase0-svgp-accuracy"]
tags:
- backlog
- precision
- decision
---

# Task: CIP-0068: apply the Phase 0 decision rules

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Apply the decision rules in CIP-0068 to the Phase 0 results on macOS and Ubuntu, and record the outcome in the CIP. Tasks for Phases 1 to 3 (blocked product, `CSvgp` and kernel, presets) are created only if the rules are met.

## Acceptance Criteria

- [x] macOS and Ubuntu results both considered
- [x] Outcome of each rule recorded in the CIP
- [x] Accuracy evidence passed to REQ-0016
- [x] If the SVGP rule is met, the exception to rule 10 is put to Neil for `docs/target-architecture.md`
- [x] Tasks for later phases created, or the CPU work stopped

## Implementation Notes

The thresholds are those in the CIP and are not to be adjusted after seeing the results.

## Related

- CIP: 0068

## Progress Updates

### 2026-12-29

Task created on acceptance of CIP-0068.

M2 results are in the CIP. The decision waits for the Ubuntu results. Two questions for it: the gradient limit of 1e-4 rules out the product, although its bound error is small; and eta does not guard the kernel stage.

### 2027-01-01

Decision recorded in the CIP and confirmed by Neil: Phases 1 to 3 stop on the CPU rule, including CPU work on `CSvgp`. The SVGP rule is met on both machines for the solve, and for solve and product, and Neil accepted the exception to rule 10 with limits on noise and jitter; `docs/target-architecture.md` is updated. The evidence is passed to REQ-0016.
