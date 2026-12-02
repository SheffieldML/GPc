---
id: "2026-12-02_cip0049-phase2-deferred-accept"
title: "CIP-0049 Phase 2: stochastic deferred acceptance with bit-exact restore"
status: "Completed"
priority: "High"
created: "2026-12-02"
last_updated: "2026-12-02"
category: "features"
related_cips: ["0049"]
owner: "Neil Lawrence"
dependencies: ["2026-12-02_cip0049-phase0-svgp-diagnostics"]
tags:
- backlog
- cip0049
- svgp
- adam
- deferred-acceptance
---

# Task: CIP-0049 Phase 2 deferred acceptance

## Description

Persist the Adam minibatch schedule, expose a bit-exact optimizer snapshot (raw stochastic params + Adam moments + schedule), implement deferred acceptance with a CRN minibatch chunk-sum decision score (not full-data ELBO), and choose the whitened variational transfer rule against the unwhitened alternative.

## Acceptance Criteria

- [x] `CAdam` persists minibatch schedule across `maximise()` calls; chunked `DeepGP.optimize` advances the schedule
- [x] `optimizer_snapshot` / `restore_optimizer_snapshot` round-trip bit-exact
- [x] `forced_reject` reproduces `no_move` on planted cases (`phase2_log.csv`)
- [x] Accept/reject uses CRN sum of minibatch ELBO estimates over the k-step chunk (`B=32`); full-data ELBO is diagnostic only
- [x] Whitened transfer is not worse than unwhitened on any seed (under CRN scoring both reject all planted merges and match control)
- [x] Pytest covers restore and forced-reject gates

## Related

- CIP: 0049

## Progress Updates

### 2026-12-02

Phase 2 complete on `cip0049-phase2-deferred-accept`. Decision rule amended away from full-data ELBO to CRN minibatch chunk sums. Whitened transfer selected as the default.
