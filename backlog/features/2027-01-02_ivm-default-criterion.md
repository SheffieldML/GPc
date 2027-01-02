---
id: "2027-01-02_ivm-default-criterion"
title: "Reconsider the default selection criterion of the IVM"
status: "Proposed"
priority: "High"
created: "2027-01-02"
last_updated: "2027-01-02"
category: "features"
related_cips: ["0072", "0073"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ivm
---

# Task: Reconsider the default selection criterion of the IVM

## Description

With learnt kernel parameters, the default `entropy` criterion usually gives a model that is no better than guessing, even with clean labels. On 16 data sets with two inputs and N=2,000, `gpc.IVM(...).optimize()` with 25 to 100 points had a mean error of 0.45 to 0.50, where `random` had 0.05 to 0.12. See the [measurements](../../cip/cip0072/experiments/learnt_2027-01-02.txt).

The `ivm` command always uses `entropy` and has no option to change it. On four similar data sets with clean labels and 100 points, its error was 25% to 28%.

CIP-0072 left the default alone, because changing it changes existing results.

## Acceptance Criteria

- [ ] A decision on the default for `gpc.IVM` and for `CIvm`, recorded in a CIP
- [ ] The `ivm` command has an option for the criterion
- [ ] If the default changes, a deprecation path or release note

## Related

- CIP: 0072, 0073 (proposes the change)
