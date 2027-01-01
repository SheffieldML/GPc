---
id: "2027-01-01_cip0072-phase1-ivm-speed"
title: "CIP-0072 Phase 1: faster IVM selection"
status: "Completed"
priority: "Medium"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "features"
related_cips: ["0072"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ivm
- performance
---

# Task: CIP-0072 Phase 1: faster IVM selection

## Description

Make point selection in `CIvm` faster without changing its results.

## Acceptance Criteria

- [x] `CNoise::getNuG` allocates nothing for likelihoods over single latents
- [x] `CIvm::updateM` fills kernel columns with `CKern::computeRow`, with the diagonal counted once
- [x] `CIvm::updateM` multiplies only by the rows of the factor that are filled
- [x] The reference tests pass with their tolerances unchanged
- [x] Timings before and after are published for `CIvm`, `CPpa` and `CSparsePpa`

## Implementation Notes

Each fix has its own commit. The expected-entropy criterion is Phase 2 and is not started.

## Related

- CIP: 0072
