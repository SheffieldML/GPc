---
id: "2026-11-25_cip0016-phase-b-sparse-coreg"
title: "CIP-0016: Phase B: sparse and coregionalisation on the wire"
status: "Completed"
priority: "Medium"
created: "2026-11-25"
last_updated: "2026-12-03"
category: "features"
related_cips: ["0016"]
owner: "Neil Lawrence"
dependencies: ["2026-11-25_cip0016-phase-a-gpc-io"]
tags:
- backlog
- interop
- gp-scuderia
---

# Task: CIP-0016 Phase B: sparse and coregionalisation on the wire

## Description

Round-trip DTCVAR/FITC/PITC with inducing inputs and `sparse_linalg`; coregionalize layout (W, kappa, outputDim, rank); priors persisted per CIP-003B.

## Acceptance Criteria

- [x] Sparse DTC/DTCVar/FITC with `inducing_inputs` and `sparse_linalg` on the wire
- [x] Coregionalize ICM/LCM (`kern.coregionalize`, `active_dims`, `likelihoods.mixed_gaussian`)
- [x] Compounds beyond the Phase A sum: `kern.prod`, `matern52`
- [x] `kern.linear` read/export and `mean.linear_basis` kernel-form rewrite (2026-12-03; goldens `ftc_linear_gaussian_prior_diag`, `ftc_linear_intercept_fixed`)
- [ ] PITC wire form (still refused; schema gap owned in gp-scuderia)
- [ ] Priors persisted per CIP-003B (deferred; not required for the current goldens)

## Related

- CIP: 0016
- Requirement: 000A

## Progress Updates

### 2026-11-25
Task created with Ready status on acceptance of CIP-0016.

### 2026-12-03
Marked Completed for the GPc surface that ships today. Sparse/coreg/prod/Laplace/deep readers landed earlier on `main`. Closing gap: `kern.linear` + CIP-0009 `mean.linear_basis` rewrite in `CInterchange`, verified against gp-scuderia linear goldens. PITC and prior persistence remain documented non-goals for this task.
