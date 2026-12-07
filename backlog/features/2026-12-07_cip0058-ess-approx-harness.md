---
id: "2026-12-07_cip0058-ess-approx-harness"
title: "CIP-0058: Parameterised ESS vs Laplace/EP harness"
status: "Completed"
priority: "Medium"
created: "2026-12-07"
last_updated: "2026-12-07"
category: "features"
related_cips: ["0058"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ess
- laplace
- ep
- verification
---

# Task: Parameterised ESS vs Laplace/EP harness

## Description

Turn `testEss` §7 into a table-driven loop over CapPointDerivs likelihoods and multiple \(\theta\)/designs, reporting mean, variance, and predictive gaps vs Laplace (and EP when available).

## Acceptance Criteria

- [x] Table-driven designs replace the single hard-coded probit block as the expandable path
- [x] Laplace columns for CapPointDerivs families already used by ESS
- [x] EP columns or explicit skip; CI smoke stays bounded
- [x] makefile / CMake stay green

## Related

- CIP: 0058

## Progress Updates

### 2026-12-07

Completed with CIP-0058 Close. `testEss` §7 harness green locally.

### 2026-12-07

Accepted with CIP-0058: table-driven `testEss` §7 smoke (probit Laplace+EP; Poisson/Student-t Laplace; EP skip protocol). Status → In Progress.

### 2026-12-07

Task created with CIP-0058 (Proposed).
