---
id: "2026-12-29_cip0067-phase3-steps-jitter"
title: "CIP-0067 Phase 3: Natural-gradient decay and starting jitter"
status: "Ready"
priority: "High"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "features"
related_cips: ["0067"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- svgp
- inducing
---

# Task: CIP-0067 Phase 3: Natural-gradient decay and starting jitter

## Description

Add an optional decay of the natural-gradient step, and an optional lower starting jitter for `CSvgp` in double precision. Defaults are unchanged. The lower jitter was only checked at fixed parameters, so test it in training before recommending it.

## Acceptance Criteria

- [ ] Decay reaches a stated final step; default is no decay
- [ ] Starting jitter is configurable; default 1e-6
- [ ] Lower jitter compared with 1e-6 in training, result recorded in the CIP
- [ ] Default results are bit-identical to before
- [ ] Unit tests

## Related

- CIP: 0067

## Progress Updates

### 2026-12-29

Task created when CIP-0067 was accepted.
