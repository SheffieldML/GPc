---
id: "2027-01-01_cip0071-phase3-python"
title: "CIP-0071 Phase 3: gpc.SVM and benchmarks"
status: "Completed"
priority: "High"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "features"
related_cips: ["0071"]
owner: "Neil Lawrence"
dependencies: ["2027-01-01_cip0071-phase2-csvm"]
tags:
- backlog
- python
- facade
- benchmark
---

# Task: CIP-0071 Phase 3: gpc.SVM and benchmarks

## Description

Add `gpc.SVM`, include LIBSVM's notice in the wheels, and publish the comparison with `SVC` and `gpc.IVM`.

## Acceptance Criteria

- [x] `gpc.SVM` takes any `gpc.kern` kernel and returns labels as supplied
- [x] `gpc.SVM` is in the leak check
- [x] LIBSVM's notice is in the built wheel
- [x] Training is at most 1.3× `SVC`'s time on the published problems
- [x] A comparison with `gpc.IVM` on the same kernel and data is published
- [x] The documentation says that outputs are not probabilities

## Implementation Notes

Publish times only where the objectives agree.

## Related

- CIP: 0071
