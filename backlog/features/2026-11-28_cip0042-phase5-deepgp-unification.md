---
id: "2026-11-28_cip0042-phase5-deepgp-unification"
title: "Deep GP uses CLinearMean for fixed skip maps"
status: "Proposed"
priority: "Low"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0042"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0042-phase1-cmean-dense-ftc"]
tags:
- backlog
- mean-function
- gpy
---

# Task: Deep GP uses CLinearMean for fixed skip maps

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

Replace `CDeepGp::meanP` with fixed `CLinearMean` objects so shallow and deep models share one concept.

## Acceptance Criteria

- [ ] `testDeepGp` and `python/tests/test_deepgp.py` pass unchanged
- [ ] CIP-0035 prototype trend is reproduced
- [ ] No change in objective values for fixed maps

## Implementation Notes

Optional phase. Learned skip paths become possible but are out of scope here.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.
