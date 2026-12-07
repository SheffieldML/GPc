---
id: "2026-12-07_cip0059-ep-cavity-poisson-studentt"
title: "CIP-0059: EP cavity moments for Poisson and Student-t"
status: "Proposed"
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

- [ ] Moment oracles gated (FD / reference)
- [ ] `setEpInference(true)` works on FTC for both families
- [ ] Smoke latent predictive finite; probit EP regression green

## Related

- CIP: 0059

## Progress Updates

### 2026-12-07

Task created with CIP-0059 (Proposed).
