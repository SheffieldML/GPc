---
id: "002B"
title: "Users can train a support vector machine with GPc's kernels at a speed comparable to scikit-learn"
status: "In Progress"
priority: "Medium"
created: "2027-01-01"
last_updated: "2027-01-01"
related_tenets: ["compose-through-interfaces", "ecosystem-interoperability", "flexibility-with-performance", "assert-and-verify", "lapack-owns-linear-algebra"]
stakeholders: ["GPc users", "maintainers", "researchers comparing GP classifiers"]
tags: ["svm", "classification", "baseline", "kernels", "performance", "facade"]
---

# REQ-002B: Users can train a support vector machine with GPc's kernels at a speed comparable to scikit-learn

## Description

A user can train a support vector classifier on a GPc kernel, from C++ or Python, and get the same solution as scikit-learn's `SVC` for the same problem, in comparable time.

**Why this matters.** The SVM is the usual non-probabilistic baseline for the IVM and for GP classifiers. Running it in another library changes the kernel code, data path and BLAS along with the method, so a difference in speed or accuracy is hard to attribute. With one kernel implementation, only the method differs.

**Who benefits.** Researchers comparing sparse GP classifiers with an SVM; users who want a fast classifier on a kernel that scikit-learn does not provide.

## Acceptance Criteria

- [ ] Binary classification trains on any GPc kernel that gives a positive semi-definite covariance
- [ ] On shared problems, the dual objective and decision values agree with `SVC` within a stated tolerance that follows from the stopping tolerance
- [ ] Training and prediction times are published against `SVC` with the same kernel parameters, `C`, stopping tolerance, cache size and thread count, and only where the solutions agree
- [ ] For the RBF kernel, training time is at most 1.3× that of `SVC` on the published problems, which include low and high input dimension
- [ ] The published results include a comparison with the IVM on the same kernel and data
- [ ] The documentation says that outputs are not probabilities and that the model has no marginal likelihood
- [ ] Any third-party code keeps its licence notice in the source and in the wheels
- [ ] Existing models are no slower
- [ ] Non-goals are explicit: linear SVMs at the scale of `LinearSVC`, sparse input matrices, and calibrated probabilities

## Notes (Optional)

The 1.3× factor is taken from [REQ-0007](./req0007_competitive-default-build.md) as a starting point. A prototype ([CIP-0071](../cip/cip0071.md)) is within it on synthetic problems, at 0.50 to 0.93 of `SVC`'s training time.

## References

- **Related Tenets**: compose-through-interfaces, ecosystem-interoperability, flexibility-with-performance, assert-and-verify, lapack-owns-linear-algebra
- **External Links**: [scikit-learn SVM guide](https://scikit-learn.org/stable/modules/svm.html), [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvm/)

## Progress Updates

### 2027-01-01 (CIP-0071 Accepted)

CIP-0071 accepted and implementation started. Status → In Progress.

### 2027-01-01

Requirement created with Proposed status.
