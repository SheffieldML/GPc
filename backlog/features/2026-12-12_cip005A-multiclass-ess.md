---
id: "2026-12-12_cip005A-multiclass-ess"
title: "CIP-005A: Implement multi-class ESS of dense GP latents"
status: "Completed"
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

[CIP-005A](../../cip/cip005A.md) extends fixed-θ ESS to CapPointDerivs block likelihoods (softmax). Joint prior is \(I_D \otimes K\) with a shared \(N\times N\) Cholesky; state is \(N\times D\).

Delivers the deferred multi-class slice of [REQ-0020](../../requirements/req0020_posterior-samples-of-latent-functions.md).

## Acceptance Criteria

- [x] `CEss` samples \(N\times D\) latents with shared \(N\times N\) Cholesky (\(I_D \otimes K\))
- [x] Python `GPRegression(..., Softmax(C)).elliptical_slice(...)` returns `(S, N, C)` samples
- [x] Softmax site log-likelihood matches `pointDerivsBlock` (testEss)
- [ ] Optional long-chain GPy softmax moment comparison (deferred; smoke + site oracle gates ship)
- [x] Smoke tests in `python/tests/test_ess.py` cover the multi-class path
- [x] Robust-max remains a typed CapPointDerivs refusal

## Implementation Notes

- Joint prior is \(I_D \otimes K\): one shared upper Cholesky `U` of the kernel Gram; ellipse via `gemm(U, Z, "t","n")` over \(N\times D\) normals
- Softmax: `gpc.likelihoods.Softmax` on `GPRegression` with `inference='laplace'`; integer or one-hot labels
- Flatten convention: `samples(s, i + N*c) = f(i,c)`; Python reshapes to `(S,N,C)`

## Related

- CIP: 005A
- CIP: 0053 (single-output ESS, closed)
- Requirement: REQ-0020

## Progress Updates

### 2026-12-12

Completed: `./testEss` and `pytest python/tests/test_ess.py` green; CIP-005A Closed.

### 2026-12-12

Task created from CIP-005A acceptance (CIP-005C Wave 2 close-out review).
