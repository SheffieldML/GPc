---
id: "2026-12-07_cip0053-laplace-ep-harness"
title: "CIP-0053: Fixed-θ Laplace/EP comparison harness"
status: "Ready"
priority: "Medium"
created: "2026-12-07"
last_updated: "2026-12-07"
category: "features"
related_cips: ["0053"]
owner: "Neil Lawrence"
dependencies: ["2026-12-07_cip0053-cgp-helper"]
tags:
- backlog
- ess
- laplace
- ep
- verification
---

# Task: Fixed-\(\theta\) Laplace/EP comparison harness

## Description

At fixed MAP (or known) \(\theta\), compare ESS sample moments and predictive probabilities to Laplace (and EP where applicable) on a small Bernoulli–probit or Poisson problem. Document tolerances as Monte Carlo + approximation discrepancy, not `MATCHTOL` alone. This is a primary acceptance use of the sampler for REQ-0020.

## Acceptance Criteria

- [ ] Harness (in `testEss` or sibling) runs ESS and Laplace at the same \(\theta\)
- [ ] Reports latent moment / predictive comparison with documented Monte Carlo tolerances
- [ ] EP comparison included where the example supports it
- [ ] Failure messages distinguish sampler bugs from expected approximation gap

## Implementation Notes

Primary scientific use of CIP-0053: isolate latent approximation error without joint \(p(\mathbf f,\theta)\) MCMC.

## Related

- CIP: 0053
- Related CIPs: 0033, 003A

## Progress Updates

### 2026-12-07

Task created on Accept of CIP-0053.
