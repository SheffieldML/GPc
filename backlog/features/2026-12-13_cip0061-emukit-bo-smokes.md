---
id: "2026-12-13_cip0061-emukit-bo-smokes"
title: "CIP-0061: Emukit-style BO surrogate adapter and smokes"
status: "Completed"
priority: "Medium"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "features"
related_cips: ["0061"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- emukit
- bayesian-optimisation
- cip0061
---

# Task: CIP-0061 Emukit BO surrogate smokes

## Description

Deliver [CIP-0061](../../cip/cip0061.md) / [REQ-0026](../../requirements/req0026_emukit-downstream-harness.md): thin `gpc.emukit.GPcModelWrapper`, optional Emukit BO-loop smoke, docs, and `GPyc[emukit]` extra. Emukit must remain optional for default CI.

## Acceptance Criteria

- [x] `gpc.emukit.GPcModelWrapper` supports `predict` / `set_data` / `optimize` / `X` / `Y` for `GPRegression` (and Sparse)
- [x] Unit tests cover the adapter without Emukit
- [x] BO smoke uses `pytest.importorskip("emukit")` and is not hard-gated in wheel CI
- [x] Docs note the recipe; optional extra listed

## Progress Updates

### 2026-12-13
Task created; CIP-0061 Accepted; implementation completed on `cip0061-emukit-bo-smokes` (8 pytest passes with Emukit).

### 2026-12-13 (closed)
Merged #247; CIP-0061 Closed; REQ-0026 Validated.
