---
id: "0029"
title: "gpc matches the GPy 1.20.0 modelling surface and defaults"
status: "In Progress"
priority: "High"
created: "2026-12-22"
last_updated: "2026-12-22"
related_tenets: ["ecosystem-interoperability", "compose-through-interfaces", "flexibility-with-performance", "assert-and-verify"]
stakeholders: ["GPy users", "modellers", "teachers", "maintainers"]
tags: ["gpy", "python", "facade", "parity", "1.20", "api", "defaults"]
---

# REQ-0029: `gpc` matches the GPy 1.20.0 modelling surface and defaults

## Description

Users moving from GPy **1.20.0** to `gpc` find every public modelling capability that 1.20.0 ships, with GPy-shaped entry points, and the defaults that change results agree with GPy 1.20.0 or differ for a documented reason. This extends [REQ-0024](./req0024_gpy-116-full-equivalence.md), which is Validated against GPy 1.16.0, to the next GPy release.

GPy 1.20.0 (GPy CIP-001F) is mostly a defaults and deprecations release: sparse inference defaults to `sparse_linalg="lq"`, paramz module paths warn, and `LFM1` is deprecated in favour of `EQ_ODE1`. The feature CIPs scheduled for the 1.20 series (aperiodic Matérn, kernel input gradients, block Laplace and softmax, state-space modernisation) ship in 1.20.0 only if they merge by GPy's freeze on 2027-01-25; otherwise they arrive in 1.20.x. This requirement tracks what 1.20.0 actually ships, not what was planned for it.

**Why this matters.** Interoperate With the GP Ecosystem means a user who upgrades GPy and also uses `gpc` should not find that the two disagree silently on the same model. Assert Invariants means agreement is checked against GPy 1.20.0, not assumed from 1.16. Flexibility Without a Performance Tax means a default chosen for parity must not silently give up the speed target in [REQ-0007](./req0007_competitive-default-build.md); where the two conflict, the trade-off is recorded.

**Who benefits.** GPy users upgrading to 1.20; teachers keeping notebooks runnable on both; maintainers who need one matrix showing what is left.

## Acceptance Criteria

- [ ] A capability matrix pinned to GPy **1.20.0** lists every public modelling surface that 1.20.0 adds or changes relative to 1.16.0, each row `ok`, `thin`, or an explicit `nongoal` with rationale
- [ ] Defaults that change numerical results (at least the sparse linear-algebra mode) either match GPy 1.20.0 or carry a documented divergence with its rationale and the opt-in that recovers GPy's behaviour
- [ ] Kernels added in GPy 1.20.0 are constructible, trainable and predictable from `gpc`, with gradient checks and GPy 1.20.0 parity within `ndlutil::MATCHTOL` or documented tolerances
- [ ] The release validation suite ([REQ-0025](./req0025_release-validation-suite.md)) runs against GPy 1.20.0 as well as 1.16.0
- [ ] Items GPy moves from 1.20.0 to 1.20.x are recorded as deferred rows, not missing ones
- [ ] Non-goals carried from REQ-0024: no `paramz` clone; no bit-identical numerics; no Python allocations inside objective, gradient or kernel `compute`

## Notes (Optional)

GPy's dates: scope checkpoint 2027-01-11, rc1 2027-01-25, final 2027-02-15. A `gpc` release aligned with 1.20.0 can be validated against rc1 and re-checked against the final tag.

## References

- **Related Tenets**: ecosystem-interoperability, compose-through-interfaces, flexibility-with-performance, assert-and-verify
- **External Links**: GPy CIP-001F (GPy 1.20 release plan); GPy CIP-0013 (sparse LQ default); GPy CIP-001C (aperiodic Matérn)

## Progress Updates

### 2026-12-22 (CIP-0066 Accepted)

CIP-0066 Accepted with the sparse default flipping to `lq` to match GPy 1.20. Status → In Progress.

### 2026-12-22

Requirement created with Proposed status after GPy CIP-001F was accepted (2026-12-21).
