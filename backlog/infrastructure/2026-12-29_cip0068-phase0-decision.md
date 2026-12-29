---
id: "2026-12-29_cip0068-phase0-decision"
title: "CIP-0068: apply the Phase 0 decision rules"
status: "Proposed"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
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

- [ ] macOS and Ubuntu results both considered
- [ ] Outcome of each rule recorded in the CIP
- [ ] Accuracy evidence passed to REQ-0016
- [ ] If the SVGP rule is met, the exception to rule 10 is put to Neil for `docs/target-architecture.md`
- [ ] Tasks for later phases created, or the CPU work stopped

## Implementation Notes

The thresholds are those in the CIP and are not to be adjusted after seeing the results.

## Related

- CIP: 0068

## Progress Updates

### 2026-12-29

Task created on acceptance of CIP-0068.

M2 results are in the CIP. The decision waits for the Ubuntu results. Two questions for it: the gradient limit of 1e-4 rules out the product, although its bound error is small; and eta does not guard the kernel stage.
