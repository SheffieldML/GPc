---
id: "2026-11-28_cip0042-phase5-deepgp-unification"
title: "Deep GP uses CLinearMean for fixed skip maps"
status: "Completed"
priority: "Low"
created: "2026-11-28"
last_updated: "2026-11-28"
category: "features"
related_cips: ["0042"]
owner: "Neil Lawrence"
dependencies: ["2026-11-28_cip0042-phase1-cmean-dense-ftc"]
tags:
- backlog
- mean-function
- gpy
---

# Task: Deep GP uses CLinearMean for fixed skip maps

> Implements a phase of [CIP-0042](../../cip/cip0042.md).

## Description

Replace `CDeepGp::meanP` with fixed `CLinearMean` objects so shallow and deep models share one concept.

## Acceptance Criteria

- [x] `testDeepGp` passes unchanged with byte-identical output (`python/tests/test_deepgp.py` not run here: the extension is not built in this environment; the Python-visible API `meanMap(ell)` is unchanged)
- [x] CIP-0035 prototype trend is reproduced (covered by the `testDeepGp` assertions)
- [x] No change in objective values for fixed maps (same `gemm` calls through `CLinearMean::compute` and `gradX`)

## Implementation Notes

Optional phase. Learned skip paths become possible but are out of scope here.

## Related

- CIP: 0042

## Progress Updates

### 2026-11-28

Task created from the accepted CIP-0042.

### 2026-11-28 (completed)

`CDeepGp::meanP` is now `std::vector<CLinearMean> meanMaps`, fixed and not in the optimiser vector. The forward push calls `CLinearMean::compute` and the backward push calls `gradX`; both issue the same BLAS calls as before, so the output of `testDeepGp` is byte-identical. The stream format is unchanged (the weight matrix is still written with `toStream`). Hidden-layer `marginalsAt` refusing an output mean is retained: the deep-GP skip map acts on layer inputs, not layer outputs, so no change was needed there. Learned skip paths remain out of scope.
