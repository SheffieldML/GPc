---
id: "2026-12-07_cip0057-optional-nuts"
title: "CIP-0057: Optional NUTS / multi-class phase"
status: "Abandoned"
priority: "Low"
created: "2026-12-07"
last_updated: "2026-12-07"
category: "features"
related_cips: ["0057"]
owner: "Neil Lawrence"
dependencies: ["2026-12-07_cip0057-python-docs"]
tags:
- backlog
- nuts
- multi-class
- optional
---

# Task: Optional NUTS / multi-class phase

## Description

If fixed path-length HMC is painful on tutorial models, add dual-averaging / NUTS-style adaptation. Optionally extend the free latent state to multi-class block likelihoods (\(N\times K\)). Not required to Close CIP-0057 first delivery.

## Acceptance Criteria

- [x] Decision recorded: ship NUTS, defer, or keep fixed leapfrog with documented defaults
- [x] If shipped: tests + docs; if deferred: CIP checkbox marked Deferred with rationale

## Related

- CIP: 0057
- Multi-class ESS: CIP-005A

## Progress Updates

### 2026-12-07 (Abandoned / Deferred)
Deferred with CIP-0057 Close: keep fixed leapfrog + burn-in dual averaging; NUTS not required for first delivery. Multi-class latents tracked under CIP-005A, not this joint CIP.

### 2026-12-07

Task created on Accept (optional phase).
