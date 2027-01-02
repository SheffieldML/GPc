---
id: "002C"
title: "Users can train an IVM quickly, and on data with some wrong labels"
status: "Implemented"
priority: "Medium"
created: "2027-01-01"
last_updated: "2027-01-02"
related_tenets: ["flexibility-with-performance", "assert-and-verify", "lapack-owns-linear-algebra"]
stakeholders: ["GPc users", "maintainers", "researchers comparing GP classifiers"]
tags: ["ivm", "classification", "active-set", "performance", "robustness"]
---

# REQ-002C: Users can train an IVM quickly, and on data with some wrong labels

## Description

A user can train an IVM whose selection time goes mostly into necessary linear algebra, and can choose a way of selecting points that still works when some training labels are wrong.

**Why this matters.** The IVM is GPc's method for large classification problems, where labels are rarely all correct. With the default criterion, a modest share of wrong labels can make the classifier no better than guessing, with nothing to warn the user.

**Who benefits.** Users of `gpc.IVM` and the `ivm` command; researchers comparing sparse classifiers.

## Acceptance Criteria

- [x] Selection is at least twice as fast as in GPc 0.1.2 on published problems, with the same active sets and predictions up to rounding
- [x] On published problems with flipped labels, at least one documented criterion does not select wrong labels more often than they occur in the data
- [x] The documentation says when to use each criterion, and that the default is sensitive to wrong labels
- [x] Results from the default settings do not change, apart from rounding and documented corrections

## References

- **Related Tenets**: flexibility-with-performance, assert-and-verify, lapack-owns-linear-algebra

## Progress Updates

### 2027-01-02 (CIP-0072 Implemented)

Selection is 3.3 to 5.0 times faster than `main` before CIP-0072, with the same active sets. `expected` and `random` do not seek out wrong labels, and [the guidance](../docs/tutorials/ivm_selection.md) says when to use each. Status → Implemented, awaiting verification.

### 2027-01-01 (CIP-0072 Accepted)

CIP-0072 accepted and Phase 1 started. Status → In Progress.

### 2027-01-01

Requirement created with Proposed status.
