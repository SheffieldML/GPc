---
id: "2026-11-28_cip0043-phase3-deepgp"
title: "CIP-0043 Phase 3: ReLU in the deep GP (C++ and Python), capability query, benchmark"
status: "Completed"
priority: "High"
created: "2026-11-28"
last_updated: "2026-12-03"
category: "features"
related_cips: ["0043", "003F", "0041"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0043-phase2-weightspace-hermite"]
tags:
- backlog
- deep-gp
- relu
- python
---

# Task: CIP-0043 Phase 3 — Deep GP

## Description

Accept `relu` / `reluard` in `deepgp.cpp` and `wrap_deepgp.cpp` `makeLayerKern`. Replace the `kernNames[ell] != "mlp"` guards for `weightspace` and `hermite` inducing with `supportsRidgeWindows()`. `mlp_init='scaled'` refuses `relu` with a typed error naming the option.

## Acceptance Criteria

- [x] `testDeepGp`: ReLU stack gradient check (as the MLP stacks), a two-layer toy fit, and a mixed per-layer stack (`relu` then `rbf`).
- [x] Python `DeepGP(kernel='relu' | 'reluard', inducing=…)` works per layer; existing error text for unsupported combinations is unchanged where tests match it.
- [x] `bench/benchGPc --kind deepgp --kern relu` runs.
- [~] Timing rows added to `docs/deepgp.md` (open measurement: re-measure on an idle machine; not a CIP-0043 blocker).
- [x] `testDeepGp` and the Python deep GP tests pass.

## Related

- CIP: 0043, 003F, 0041

## Progress Updates

### 2026-11-28

Task created, Proposed (blocked on Phase 2).

### 2026-11-29

Implemented. Findings worth keeping:

- Two capability queries, not one: `supportsRidgeWindows()` and a new `supportsHermiteWindows()` (ArcCosine has ridge windows but no Hermite hooks). Compounds mirror `wsSelectCompoundSignal` without throwing.
- `mlpard` now passes both gates, which the name check refused. It is covered by the same frozen-noise FD gate as ReLU in `testDeepGp` (about 1e-9 relative), so the existing Python test that expected `mlpard` + `weightspace` to be refused now expects `rbfard` to be refused instead, with the new message text.
- The `weightspace` and `hermite` error text changed (it now lists the admitted kernels). No Python test matched the old Hermite text; the `weightspace` test was updated.
- `mlp_init='scaled'` refuses `relu` / `reluard` with the existing prefix plus a note that ReLU is positively homogeneous, so the weight scale is absorbed by the variance.
- Gates: 10 FD stacks (relu, reluard, mlpard, mixed relu/rbf in both orders, points / weightspace / hermite), three fits whose ELBO improves. Python suite: 198 passed, 2 skipped (unchanged skips).
- Timing rows are not added. The machine had a load average above 180 on 8 cores from unrelated notebook jobs, and RBF alone varied 685 to 1529 ms/step between runs.

### 2026-12-03

Marked Completed with CIP-0043 Closed. The `docs/deepgp.md` ReLU timing rows stay an open measurement.
