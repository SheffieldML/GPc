---
id: "2026-12-07_cip0053-likelihood-adapter"
title: "CIP-0053: Elementwise likelihood adapter for ESS"
status: "Completed"
priority: "High"
created: "2026-12-07"
last_updated: "2026-12-07"
category: "features"
related_cips: ["0053"]
owner: "Neil Lawrence"
dependencies: ["2026-12-07_cip0053-cess-core"]
tags:
- backlog
- ess
- likelihood
- noise
---

# Task: Elementwise likelihood adapter for ESS

## Description

Provide a thin sum-of-site log-density path for the CIP-003A elementwise families used in Phase 1 (Bernoulli–probit, Student-t, Poisson, and siblings already on the Laplace path). Refuse unsupported `CNoise` types with a typed error that names the type. Prefer existing `pointDerivsBlock` / `ndlnoise::*LogDensity` oracles; do not add hot-path per-element virtuals.

## Acceptance Criteria

- [x] ESS can evaluate \(\sum_i\log p(y_i\mid f_i)\) for Phase-1 elementwise families
- [x] Dimension asserts on \(y\) / \(f\) fire before evaluation
- [x] Unsupported noise types fail with a clear typed message
- [x] Softmax / robust-max multi-class remain refused in this phase (optional later)

## Implementation Notes

Align with CIP-0027 batched-oracle rule and target-architecture rules 2 and 5.

## Related

- CIP: 0053
- Related CIPs: 0027, 003A

## Progress Updates

### 2026-12-07

`essLogLikelihood` sums Gaussian `gaussianLogDensity` and `pointDerivsBlock` logp for CapPointDerivs families. `testEss` matches Poisson and Student-t oracles, refuses a y/f shape mismatch, and refuses `ncnm` and softmax by type name.

### 2026-12-07

Task created on Accept of CIP-0053.
