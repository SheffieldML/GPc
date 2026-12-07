---
id: "2026-12-07_cip0053-docs-tutorial"
title: "CIP-0053: ESS docs and Laplace-vs-ESS tutorial note"
status: "Ready"
priority: "Low"
created: "2026-12-07"
last_updated: "2026-12-07"
category: "documentation"
related_cips: ["0053"]
owner: "Neil Lawrence"
dependencies: ["2026-12-07_cip0053-python-facade", "2026-12-07_cip0053-laplace-ep-harness"]
tags:
- backlog
- ess
- documentation
---

# Task: ESS docs and Laplace-vs-ESS tutorial note

## Description

Document ESS in the sampling / optimisers docs with the joint-vs-conditional caveat from CIP-0053, cross-link from `docs/optimisers.md`, and add a short tutorial or notebook note contrasting Laplace mode with ESS samples on a small classification or Poisson example.

## Acceptance Criteria

- [ ] Sampling note cites fixed-\(\theta\) vs joint MCMC (Murray / Stan analysis pointer)
- [ ] `docs/optimisers.md` cross-links to ESS
- [ ] Small example contrasts Laplace mode with ESS draws
- [ ] Non-goals (joint whitened HMC/NUTS, sparse) stated where users look first

## Related

- CIP: 0053
- Documentation: `docs/optimisers.md`, `docs/target-architecture.md`

## Progress Updates

### 2026-12-07

Task created on Accept of CIP-0053.
