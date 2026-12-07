---
id: "2026-12-07_cip0053-python-facade"
title: "CIP-0053: gpc.inference.elliptical_slice + refusal tests"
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
- python
---

# Task: `gpc.inference.elliptical_slice` + refusal tests

## Description

Expose ESS through the Python façade as `gpc.inference.elliptical_slice(model, ...)`, returning a result object analogous to `hmc` (samples, log-likelihood trace, CSV helper). Refuse sparse / SVGP / DeepGP / models without a dense FTC prior on training \(\mathbf f\).

## Acceptance Criteria

- [x] `gpc.inference.elliptical_slice` returns samples + log-lik trace with CSV export
- [x] Seed / burn-in / thin (or equivalent) controls documented
- [x] Refusal tests for SVGP, sparse, and unsupported shapes
- [x] At least one Python test covering a small dense non-Gaussian model

## Implementation Notes

Mirror the CIP-003B `hmc` pattern: sampling stays in C++; NumPy crosses the boundary after the chain.

## Related

- CIP: 0053
- Related: `backlog/features/2026-11-25_cip003b-python-hmc.md`

## Progress Updates

### 2026-12-07

`gpc.inference.elliptical_slice` wraps `CGp::ellipticalSlice`. `python/tests/test_ess.py`: dense probit shape and CSV, seed match, sparse and SVGP alias `GpcError` (not FTC), `CSvgp` and `DeepGP` `TypeError`. Five tests passed.

### 2026-12-07

Task created on Accept of CIP-0053.
