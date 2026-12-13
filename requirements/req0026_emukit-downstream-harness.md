---
id: "0026"
title: "GPyc can act as a surrogate in an Emukit-style BO loop"
status: "In Progress"
priority: "Low"
created: "2026-12-12"
last_updated: "2026-12-13"
related_tenets: ["ecosystem-interoperability", "compose-through-interfaces"]
stakeholders: ["BO users", "Emukit users", "maintainers"]
tags: ["emukit", "bayesian-optimisation", "downstream", "integration"]
---

# REQ-0026: GPyc can act as a surrogate in an Emukit-style BO loop

## Description

Users who drive Bayesian optimisation or experimental design through Emukit-shaped loops can plug **GPyc** in as the surrogate model for a documented, minimal acquisition → suggest → observe → update recipe. Emukit remains an **optional** dependency; GPyc’s default unit CI must not require it.

This is a **downstream consumer** harness, not GPy modelling parity. It starts only after [REQ-0025](./req0025_release-validation-suite.md) is Validated.

**Why this matters.** Ecosystem Interoperability beyond GPy: SheffieldML’s BO stack should be able to sit on the same C++-backed façade. Compose Through Interfaces: a thin adapter, not a fork of Emukit’s model graph inside GPc.

**Who benefits.** BO / Emukit users evaluating GPyc; maintainers tracking optional integration without bloating the hard gate.

## Acceptance Criteria

- [x] A documented Emukit-style (or Emukit-wrapper) loop runs with `gpc.GPRegression` (or Sparse) as the surrogate for a toy 1-D objective
- [x] Automated smoke tests skip or xfail cleanly when Emukit is not installed
- [x] Default GPyc unit / wheel CI does **not** hard-require Emukit
- [x] Non-goals: porting Emukit’s full test tree; implementing new acquisition functions inside GPc

## Notes (Optional)

HOW: [CIP-0061](../cip/cip0061.md). Unblocked: [CIP-0060](../cip/cip0060.md) Closed / [REQ-0025](../requirements/req0025_release-validation-suite.md) Validated. Validate when CIP-0061 Closes.

## References

- **Related Tenets**: ecosystem-interoperability, compose-through-interfaces
- **External Links**: [Emukit](https://github.com/EmuKit/emukit)

## Progress Updates

### 2026-12-12
Requirement proposed (Wave 3 of release-validation delivery plan); implementation deferred until CIP-0060 Closed.

### 2026-12-12 (unblocked)
CIP-0060 Closed and REQ-0025 Validated. REQ-0026 / CIP-0061 remain **Proposed** pending Accept.

### 2026-12-13
CIP-0061 Implemented; acceptance criteria met locally. REQ remains In Progress until CIP Close → Validated.
