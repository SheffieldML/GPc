---
id: "2026-12-15_cip0065-cdeepgplvm-core"
title: "CIP-0065: CDeepGplvm native core and checkGradients"
status: "Completed"
priority: "High"
created: "2026-12-15"
last_updated: "2026-12-15"
category: "features"
related_cips: ["0065"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- deepgp
- gplvm
- cip0065
---

# Task: CDeepGplvm native core

## Description

Implement `CDeepGplvm` as a two-layer collapsed hierarchy (MRD leaf + Bayesian GP-LVM parent), with `setObservations` / `dL/dY` hooks on `CBayesGplvm` so the parent observes the leaf mean and gradients chain. Add `testDeepGplvm` with finite ELBO and `checkGradients`.

## Acceptance Criteria

- [x] `CDeepGplvm` builds for V≥2 views and L=2 latent widths
- [x] Objective sums leaf + parent VarDTC − one KL per layer
- [x] Leaf μ used as parent Y; parent `dL/dY` added into leaf `gMu`
- [x] `testDeepGplvm` gradient check passes (isotropic RBF views)
- [x] Makefile target wired into `tests` / `matio-tests` as appropriate

## Related

- CIP: 0065

## Progress Updates

### 2026-12-15
Task created; worktree `GPc-cip0065` / branch `cip0065-deep-gplvm`.

### 2026-12-15 (done)
`./testDeepGplvm` green: ELBO finite, `computeVarDtcGradY` FD, joint `checkGradients`, staged optimise smoke.
