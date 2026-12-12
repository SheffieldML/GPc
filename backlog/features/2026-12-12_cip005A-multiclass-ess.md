---
id: "2026-12-12_cip005A-multiclass-ess"
title: "CIP-005A: Implement multi-class ESS of dense GP latents"
status: "Ready"
priority: "Medium"
created: "2026-12-12"
last_updated: "2026-12-12"
category: "features"
related_cips: ["005A", "0053"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ess
- multi-class
- softmax
- robust-max
- posterior-samples
---

# Task: CIP-005A — Multi-class elliptical slice sampling of dense GP latents

## Description

[CIP-005A](../../cip/cip005A.md) is now Accepted. This task tracks the implementation work: extend the existing ESS sampler (`CEllipticalSliceSampler`) to handle multi-class likelihoods (softmax, robust-max) where the latent space is `(N × C)` with a block-diagonal Cholesky.

Delivers the deferred multi-class slice of [REQ-0020](../../requirements/req0020_posterior-samples-of-latent-functions.md).

## Acceptance Criteria

- [ ] `CEllipticalSliceSampler` correctly samples `(N × C)` joint latents via block Cholesky ESS
- [ ] Python `GPClassification(..., num_classes=C).elliptical_slice(...)` returns `(S, N, C)` samples
- [ ] `checkGradients` (or equivalent log-likelihood consistency) passes on each class-specific likelihood
- [ ] Reference comparison against GPy `softmax_regression_ep` marginals within `ndlutil::MATCHTOL`
- [ ] Smoke tests in `python/tests/test_ess.py` cover the multi-class path

## Implementation Notes

- Block Cholesky: compute one `L_c` per output `c` from the shared RBF kernel evaluated at X; stack blocks to form `L` for joint ESS proposal
- Softmax likelihood: `gpc.likelihoods.Softmax` or use the existing `CCategoricalNoise`
- Respect the "Assert Invariants" tenet: dimension checks before writing into the joint Cholesky block
- Performance tenet: the block structure should allow each `L_c` to be pre-factored once per hyperparameter update, not once per ESS step

## Related

- CIP: 005A
- CIP: 0053 (single-output ESS, closed)
- Requirement: REQ-0020

## Progress Updates

### 2026-12-12

Task created from CIP-005A acceptance (CIP-005C Wave 2 close-out review).
