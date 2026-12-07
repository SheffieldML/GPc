---
id: "2026-12-07_cip005A-multiclass-ess"
title: "CIP-005A: Multi-class (block) elliptical slice sampling"
status: "Proposed"
priority: "Low"
created: "2026-12-07"
last_updated: "2026-12-07"
category: "features"
related_cips: ["005A"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ess
- multi-class
- softmax
---

# Task: Multi-class (block) elliptical slice sampling

## Description

Carry CIP-0053’s deferred multi-class phase: ESS over \(N\times K\) (or block) latents for softmax / robust-max at fixed \(\theta\).

## Acceptance Criteria

- [ ] Block likelihood adapter + state layout
- [ ] Typed refuses for unsupported mixes
- [ ] Verification gate + build wiring

## Related

- CIP: 005A

## Progress Updates

### 2026-12-07

Task created with CIP-005A (Proposed).
