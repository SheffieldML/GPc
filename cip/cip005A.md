---
author: "Neil Lawrence"
created: "2026-12-07"
id: "005A"
last_updated: "2026-12-12"
status: "Closed"
compressed: true
related_requirements: ["0020"]
related_cips: ["0053", "003A", "0057", "0058"]
tags:
- cip
- ess
- multi-class
- softmax
- robust-max
title: "Multi-class elliptical slice sampling of dense GP latents"
---

# CIP-005A: Multi-class elliptical slice sampling of dense GP latents

> CIPs describe HOW to achieve requirements (WHAT). This CIP completes the **deferred multi-class** slice of [REQ-0020](../requirements/req0020_posterior-samples-of-latent-functions.md) left open when [CIP-0053](./cip0053.md) Closed its elementwise first delivery.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work
- [x] In Progress - Actively being implemented
- [x] Implemented - Work complete, awaiting verification
- [x] Closed - Verified and complete
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Extend fixed-\(\theta\) ESS to **block** likelihoods (softmax / robust-max): latent state \(N\times K\) (or the GPc block layout already used by EP/Laplace multi-class), site log-likelihood via block `pointDerivs`, and prior \(\mathbf f\sim\mathcal N(\boldsymbol\mu,\mathbf K)\) with the same kernel-only Gram convention as CIP-0053.

**Which requirements?** Remaining multi-class slice of [REQ-0020](../requirements/req0020_posterior-samples-of-latent-functions.md).

## Motivation

CIP-0053 explicitly deferred multi-class so elementwise ESS, CLI, and Python could Close. Softmax / robust-max already expose CapPointDerivs for Laplace; users who need MCMC gold standards for multi-class still have no ESS path.

## Detailed Description

- Generalise `CEss` / `essLogLikelihood` (or a `CEssBlock` sibling) to `blockSize()>1`.
- `prepareEssPrior` / `ellipticalSlice` accept multi-output / block layouts with typed errors for unsupported mixes.
- Verification: analytic Gaussian multi-output if applicable; small softmax grid or Laplace-mean band; refuse paths stay typed.
- Python / CLI: extend façades or document multi-class-only C++ until façades catch up (decide on Accept).

### Non-goals

- Joint whitened HMC multi-class ([CIP-0057](./cip0057.md) optional phase).
- New multi-class EP theory.
- Changing CIP-0053 elementwise defaults.

## Implementation Plan

1. Accept → backlog.
2. Block likelihood adapter + state layout.
3. `CGp` helpers + tests.
4. Façade / docs as scoped on Accept.
5. Validate remaining REQ-0020 multi-class criteria; Close.

## Backward Compatibility

- Additive. Elementwise ESS unchanged.
- Call sites that refused `blockSize()!=1` begin to accept supported block types.

## Testing Strategy

- Shape / refuse gates; small multi-class moment or Laplace-band gate; makefile + CMake.

## Related Requirements

- [REQ-0020](../requirements/req0020_posterior-samples-of-latent-functions.md)

## Implementation Status

- [x] Draft this CIP (Proposed); CIP-0053 deferred checkbox retained as historical
- [x] Accept → backlog
- [x] Block ESS core + tests
- [x] CGp / façade / docs
- [x] REQ-0020 multi-class criteria Validated; Close

## Progress Updates

### 2026-12-12
In Progress: multi-column `CEss` with shared \(N\times N\) Cholesky (\(I_D\otimes K\)); `essLogLikelihood` block path via CapPointDerivs; `prepareEssPrior` multi-output; Python `(S,N,C)` reshape; robust-max typed refuse.

### 2026-12-07
Proposed to carry CIP-0053’s deferred multi-class phase as its own CIP.


### 2026-12-12 (Compression)
Distilled into formal docs: [docs/optimisers.md](../docs/optimisers.md), [docs/python-facade.md](../docs/python-facade.md), and related tutorials / capability matrix. Marked `compressed: true`.

## References

- [CIP-0053](./cip0053.md), [CIP-003A](./cip003A.md) softmax / robust-max
