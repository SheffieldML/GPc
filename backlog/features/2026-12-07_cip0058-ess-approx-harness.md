---
id: "2026-12-07_cip0058-ess-approx-harness"
title: "CIP-0058: Parameterised ESS vs Laplace/EP harness"
status: "Proposed"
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

- [ ] Table-driven designs replace the single hard-coded probit block as the expandable path
- [ ] Laplace columns for CapPointDerivs families already used by ESS
- [ ] EP columns or explicit skip; CI smoke stays bounded
- [ ] makefile / CMake stay green

## Related

- CIP: 0058

## Progress Updates

### 2026-12-07

Task created with CIP-0058 (Proposed).
