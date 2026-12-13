---
id: "2026-12-13_cip005C-fill-thin-notebook-cells"
title: "CIP-005C: fill thin Notebook cells for Wave 1–2 surfaces"
status: "Completed"
priority: "Low"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "documentation"
related_cips: ["005C"]
owner: "Neil Lawrence"
dependencies: ["2026-12-13_cip005C-refresh-tutorial-checklist"]
tags:
- backlog
- gpy
- notebooks
- teaching
- cip005C
---

# Task: CIP-005C — fill thin Notebook matrix cells

## Description

Several [capability matrix](../../docs/gpy-116-capability-matrix.md) model rows are `ok` with **thin** teaching (empty Notebook column or script-only). Wave 4 called for notebook ports. Prefer short package-local notebooks or documented Colab links under SheffieldML/notebook — native CLI remains primary share format ([REQ-0009](../../requirements/req0009_gpy-tutorial-parity-native.md)).

Priority surfaces (already have Python examples or constructors):

1. Sparse EP classification (`examples/sparse_ep_classification.py`)
2. IVM (`examples/ivm_unitsquare.py`)
3. SVI Bayesian GPLVM (`gpc.SviBayesianGPLVM`)
4. Hensman `SVGP` / `CSvgp` (distinct from collapsed DTCVAR notebook)

## Acceptance Criteria

- [x] Each priority surface has either a package-local notebook under `python/examples/` or an explicit matrix Notebook cell pointing at SheffieldML/notebook
- [x] Matrix Notebook column updated; no new `missing` modelling rows
- [x] Smoke: notebook or twin script runs under current `gpc` without local C++ rebuild instructions beyond `python/README.md`

## Implementation Notes

- Scripts already count as teaching for release validation; notebooks are for the matrix bar and teachers.
- Do not block on ParameterTree / CIP-005F.

## Related

- CIP: 005C
- Depends: `2026-12-13_cip005C-refresh-tutorial-checklist`
- Notebooks: `sparse_ep_classification`, `ivm_unitsquare`, `svi_bayesian_gplvm`, `hensman_svgp`

## Progress Updates

### 2026-12-13

Task created as CIP-005C backlog breakdown (Wave 4 teaching).

### 2026-12-13 (completed)

Added four Colab-ready notebooks (+ SVI/SVGP twin scripts). Matrix Notebook cells filled; subset checklist updated. Smoke: all four `.py` twins pass under `PYTHONPATH=python`.
