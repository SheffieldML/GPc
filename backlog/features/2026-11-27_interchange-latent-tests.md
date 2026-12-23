---
id: "2026-11-27_interchange-latent-tests"
title: "Verify GPc against the gp-scuderia GP-LVM fixtures"
status: "Completed"
priority: "High"
created: "2026-11-27"
last_updated: "2026-12-23"
category: "features"
related_cips: ["0016", "0017"]
owner: "Neil Lawrence"
dependencies: ["2026-11-27_interchange-latent-bound-psi"]
tags:
- backlog
- interchange
- gplvm
- gp-scuderia
---

# Task: Verify GPc against the gp-scuderia GP-LVM fixtures

> Driven by gp-scuderia CIP-0006 (GP-LVM comparison tier). The wire format is defined there:
> `models.bayesian_gplvm` with a `latent` block and no `data.X`; the schema, fixtures and the
> GPy reference values live in `gp-scuderia`. GPc implements the reader and two operations.

## Description

Add tests following the project tenet (assert and verify against a reference): GPc reads the gp-scuderia GP-LVM goldens and agrees with the GPy reference values for `bound_without_kl`, `kl` and the psi statistics. Include the oracle-free checks that need no GPy.

## Acceptance Criteria

- [x] With S close to 0, `bound_without_kl` equals the log likelihood of the equivalent `dtcvar` sparse regression at inputs mu (2026-12-23)
- [x] psi1 and psi2 agree with Monte Carlo expectations of the kernel under q(X) within sampling error (2026-12-23)
- [x] Agreement with `gp-scuderia/examples/latent/bgplvm_rbf_ard.json` reference values at the tolerances recorded there (`testInterchange`, 2026-12-03)
- [x] Gradient: `checkGradients` passes for the latent parameters on the fixture (2026-12-23; central differences on all 45 optimised parameters)

## Implementation Notes

The golden file is produced in gp-scuderia (CIP-0006 step 3); until it lands, test against the first two checks. gp-scuderia's `scripts/check_latent_ops.py` is the model for the oracle-free checks.

## Related

- CIP: 0016 (interchange), 0017 (psi statistics and Bayesian GP-LVM)
- gp-scuderia: `cip/cip0006.md`, backlog `2026-11-27_gplvm-runner-ops`

## Progress Updates

### 2026-11-27
Task created with Proposed status.

### 2026-12-03
Golden agreement done with the latent reader. Collapse-to-sparse, Monte Carlo psi and gradient checks remain.

### 2026-12-23
Completed in `testInterchange`. The fixtures had moved to per-profile `x-reference` blocks with
queries in `x-query`, which broke every golden check when run against current gp-scuderia (GPc CI
skips them); the tests now select `gpy@1.16.0` or the single profile. New checks:
- Collapse: with S = 1e-12, `bound_without_kl` equals the sum of the three single-output `dtcvar`
  sparse bounds at X = mu to 2e-13 once Kuu jitter matches. The sparse `CGp` path adds no Kuu
  jitter unless factorisation fails, while the latent reader always adds 1e-6 (GPy VarDTC); that
  difference alone moves the bound by 1.7e-3, so the check sets the latent jitter to 0.
- Monte Carlo psi0/psi1/psi2 with 20000 samples per point agree within 5 standard errors
  (worst psi1 entry 2.1 standard errors).
- Central differences on all 45 optimised parameters (kernel, noise, Z, mu, S): worst relative
  error 1e-6. `COptimisable::checkGradients` only prints, so the test runs its own comparison.
