---
id: "2026-12-07_cip0053-laplace-ep-harness"
title: "CIP-0053: Fixed-θ Laplace/EP comparison harness"
status: "Completed"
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

- [x] Harness (in `testEss` or sibling) runs ESS and Laplace at the same \(\theta\)
- [x] Reports latent moment / predictive comparison with documented Monte Carlo tolerances
- [x] EP comparison included where the example supports it
- [x] Failure messages distinguish sampler bugs from expected approximation gap

## Implementation Notes

Primary scientific use of CIP-0053: isolate latent approximation error without joint \(p(\mathbf f,\theta)\) MCMC.

## Related

- CIP: 0053
- Related CIPs: 0033, 003A

## Progress Updates

### 2026-12-07

`testEss` runs ESS, Laplace, and EP on one fixed-\(\theta\) Bernoulli–probit design. Mean absolute latent deviations were about 0.11 (Laplace) and 0.07 (EP); predictive-probability deviations about 0.03 and 0.02. The band is wider than `MATCHTOL`. A deviation past the ceiling is reported as a sampler failure; a deviation past the band but under the ceiling is an approximation gap.

### 2026-12-07

Task created on Accept of CIP-0053.
