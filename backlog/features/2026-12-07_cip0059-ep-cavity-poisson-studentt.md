---
id: "2026-12-07_cip0059-ep-cavity-poisson-studentt"
title: "CIP-0059: EP cavity moments for Poisson and Student-t"
status: "Completed"
priority: "Medium"
created: "2026-12-07"
last_updated: "2026-12-07"
category: "features"
related_cips: ["0059"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ep
- cavity-moments
- poisson
- student-t
---

# Task: EP cavity moments for Poisson and Student-t

## Description

Implement and verify cavity-moment oracles, advertise `CapCavityMoments`, and enable dense FTC EP for Poisson and Student-t.

## Acceptance Criteria

- [x] Moment oracles gated (FD / reference)
- [x] `setEpInference(true)` works on FTC for both families
- [x] Smoke latent predictive finite; probit EP regression green

## Related

- CIP: 0059

## Progress Updates

### 2026-12-07

Completed with CIP-0059 Close.

### 2026-12-07

Accepted with CIP-0059 (Gauss–Hermite cavity density matching). Status → In Progress.

### 2026-12-07

Task created with CIP-0059 (Proposed).
