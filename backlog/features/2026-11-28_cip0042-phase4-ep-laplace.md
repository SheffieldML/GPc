---
id: "2026-11-28_cip0042-phase4-ep-laplace"
title: "Prior mean in EP and Laplace inference"
status: "Proposed"
priority: "Medium"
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

# Task: Prior mean in EP and Laplace inference

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

Pass mu(X) as the prior mean to the EP engine (do not shift discrete targets) and implement Laplace mode finding with f = mu + K a.

## Acceptance Criteria

- [ ] EP posterior agrees with GPy EP with `mean_function` on a classification fixture
- [ ] Laplace passes `checkGradients` and agrees with an independent dense Newton solve with the mean added
- [ ] Zero mean reproduces current EP and Laplace results bit-for-bit

## Implementation Notes

`CGp` EP currently reads `*py` directly. GPy does not implement Laplace with a mean function; this goes beyond GPy.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.
