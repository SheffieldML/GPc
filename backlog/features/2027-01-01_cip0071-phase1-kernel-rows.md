---
id: "2027-01-01_cip0071-phase1-kernel-rows"
title: "CIP-0071 Phase 1: fast kernel rows"
status: "Completed"
priority: "High"
created: "2027-01-01"
last_updated: "2027-01-01"
category: "features"
related_cips: ["0071"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernels
- performance
---

# Task: CIP-0071 Phase 1: fast kernel rows

## Description

Add `CKern::computeRow`, which fills part of one row of the kernel matrix. Stationary and inner-product kernels use one BLAS call instead of a virtual call per data point.

## Acceptance Criteria

- [x] `computeRow` agrees with `computeElement`, and with `diagComputeElement` on the diagonal, for every kernel tested
- [x] Partial ranges leave the rest of the buffer untouched
- [x] Kernels with active dimensions, ARD kernels and products give correct values through the default
- [x] Compound kernels add their components' rows, including White and Bias

## Implementation Notes

The matrix-vector product lives in `CMatrix`, in line with CIP-005B.

## Related

- CIP: 0071
