---
id: "2026-12-13_cip005C-refresh-tutorial-checklist"
title: "CIP-005C: refresh tutorial ↔ façade checklist after Waves 1–4"
status: "Completed"
priority: "Medium"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "documentation"
related_cips: ["005C"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- gpy
- documentation
- teaching
- cip005C
---

# Task: CIP-005C — refresh tutorial ↔ façade checklist

## Description

Wave 4 of [CIP-005C](../../cip/cip005C.md) left `python/docs/subset_checklist.md` and the packaging row in [docs/gpy-116-capability-matrix.md](../../docs/gpy-116-capability-matrix.md) as **thin**. Several deferred rows still claim CIP-005A / CIP-0055 as open though both are Closed. Refresh the checklist so teaching status matches the closed child CIPs and current façades (SVI BGPLVM, Hensman `SVGP`, sparse EP, IVM, multi-class ESS, Windows wheels).

## Acceptance Criteria

- [x] `python/docs/subset_checklist.md` “Still deferred or thin” table updated: Closed Wave 1–2 / 005A / 0055 rows marked Done; only ParameterTree (005F) and intentional non-goals remain open
- [x] Main checklist rows mention Wave-2 façades where still wrong (e.g. SVI BGPLVM “CLI-first”, collapsed `SVGP` alias note)
- [x] Capability matrix packaging row “Tutorial ↔ façade checklist” moves from `thin` → `ok` (or stays `thin` with a single explicit residual sentence)
- [x] [docs/python-facade.md](../../docs/python-facade.md) gaps table stays consistent with the checklist

## Implementation Notes

- Do not invent new notebooks here unless a checklist cell is empty for a Closed capability that already has an `examples/*.py` twin — linking the script is enough.
- ParameterTree stays gated; do not claim Wave 3 Done.
- Thin notebook cells deferred to [`2026-12-13_cip005C-fill-thin-notebook-cells`](./2026-12-13_cip005C-fill-thin-notebook-cells.md).

## Related

- CIP: 005C
- Docs: `python/docs/subset_checklist.md`, `docs/gpy-116-capability-matrix.md`, `docs/python-facade.md`

## Progress Updates

### 2026-12-13

Task created as CIP-005C backlog breakdown (Wave 4 residue).

### 2026-12-13 (completed)

Refreshed `subset_checklist.md` (SVGP Hensman note, SVI BGPLVM façade, classification sparse EP/IVM/knobs, ESS multi-class Done, Windows Done). Matrix teaching row → `ok`. Façade gaps intro aligned; ParameterTree remains the open product gap.
