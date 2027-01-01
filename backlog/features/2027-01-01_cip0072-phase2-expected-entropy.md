---
id: "2027-01-01_cip0072-phase2-expected-entropy"
title: "CIP-0072 Phase 2: the expected-entropy criterion"
status: "Completed"
priority: "Medium"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "features"
related_cips: ["0072"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ivm
---

# Task: CIP-0072 Phase 2: the expected-entropy criterion

## Description

Add `expected` as an optional selection criterion for `CIvm`. The default stays `entropy`.

## Acceptance Criteria

- [x] Real-data test against `entropy` and `random`, with learnt kernel parameters and a decision rule fixed beforehand (go)
- [x] `CNoise`, `CIvm` and `gpc.IVM` support `expected` for probit (and `CIvm` for Gaussian noise), and raise a typed error for unsupported likelihoods
- [x] The tests listed in the CIP
- [x] The extra cost per selection is measured

## Related

- CIP: 0072
