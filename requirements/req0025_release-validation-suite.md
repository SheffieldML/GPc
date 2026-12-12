---
id: "0025"
title: "Installed GPyc passes a pinned release-validation suite"
status: "Validated"
priority: "High"
created: "2026-12-12"
last_updated: "2026-12-12"
related_tenets: ["assert-and-verify", "ecosystem-interoperability"]
stakeholders: ["maintainers", "releasers", "GPy porters"]
tags: ["release", "validation", "wheels", "gpy", "ci"]
---

# REQ-0025: Installed GPyc passes a pinned release-validation suite

## Description

A maintainer can run a **release-validation** suite against an installed GPyc wheel (not only an editable source tree) and know the modelling surface claimed in the GPy 1.16 capability matrix still constructs, trains or evaluates an objective, and predicts or samples within documented tolerances. Public `gpc` names without a matrix row or explicit non-goal fail CI.

This is the GPc counterpart of GPy’s CIP-001D `release_validation/` gate. It serves [REQ-0024](./req0024_gpy-116-full-equivalence.md)’s automated-checks criterion without cloning `GPy.testing`.

**Why this matters.** Assert Invariants and Verify Against Reference: shipping a wheel that imports is not enough; idioms that users copy from GPy must stay green. Ecosystem Interoperability: the gate is the living contract with GPy 1.16 recipes.

**Who benefits.** Releasers cutting `0.1.0` and later; contributors who need a short “is the façade still release-shaped?” check.

## Acceptance Criteria

- [x] Idiom tests cover every `ok` / `thin` modelling row in [docs/gpy-116-capability-matrix.md](../docs/gpy-116-capability-matrix.md) (construct → optimize or objective → predict or sample)
- [x] A CI check fails if a public `gpc` modelling name lacks a matrix row or a non-goal rationale
- [x] Interchange / wire round-trips for a documented core subset stay within `ndlutil::MATCHTOL` (or documented bands)
- [x] Suite runs on a **repaired wheel** install path (extends [python/scripts/smoke_installed_gpc.py](../python/scripts/smoke_installed_gpc.py))
- [x] Explicit non-goals: cloning `GPy.testing`; bit-identical numerics; requiring Emukit in the default CI job ([REQ-0026](./req0026_emukit-downstream-harness.md))

## Notes (Optional)

HOW: [CIP-0060](../cip/cip0060.md) (**Closed**). Emukit / BO consumer tests are [REQ-0026](./req0026_emukit-downstream-harness.md), not this requirement.

## References

- **Related Tenets**: assert-and-verify, ecosystem-interoperability
- **External Links**: GPy CIP-001D release validation; GPy 1.16.0

## Progress Updates

### 2026-12-12
Requirement proposed from the GPyc release-validation delivery plan.

### 2026-12-12 (validated)
CIP-0060 Closed: idioms + matrix CI + persistence + soft-gated workflow / wheel `test-command` green locally.
