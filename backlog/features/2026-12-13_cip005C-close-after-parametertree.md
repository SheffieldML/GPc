---
id: "2026-12-13_cip005C-close-after-parametertree"
title: "CIP-005C: validate REQ-0024 and Close after CIP-005F"
status: "Completed"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "features"
related_cips: ["005C", "005F"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- gpy
- parametertree
- cip005C
- cip005F
- gate
---

# Task: CIP-005C — Close after ParameterTree (Wave 3 gate)

## Description

[CIP-005C](../../cip/cip005C.md) Waves 1–2 and packaging (0055 / 0060 / 005A) are Closed. For GPyc **0.1.0**, `ParameterTree` is documented as a **post-release** `nongoal` (path APIs ship). Closing this CIP still waits on [CIP-005F](../../cip/cip005F.md) after [CIP-005B](../../cip/cip005B.md) Part 4 (or an explicit Validated decision that leaves ParameterTree deferred forever).

This task is the umbrella **close checklist**. It does **not** implement ParameterTree (that waits until CIP-005F is Accepted and gets its own backlog). It tracks the gate and the validation steps that Close 005C.

## Acceptance Criteria

- [x] GPyc `0.1.0` published to PyPI (version bump + docs already prepared 2026-12-13)
- [x] Capability matrix: `ParameterTree` → `nongoal` for 0.1.0 (path APIs); REQ-0024 path criterion checked
- [x] CIP-005B Part 4 landed (contiguous leaves) — or 005F Accept records an alternate storage path
- [x] CIP-005F Accepted → implementation backlog spawned → Closed
- [x] Capability matrix: `ParameterTree` row → `ok` when 005F lands
- [x] REQ-0024 acceptance criterion “Parameter API identity…” checked; status → Validated
- [x] CIP-005C status → Closed (`compressed: false`); progress note points at 005F + matrix
- [x] Teaching checklist / façade gaps no longer list ParameterTree as the sole product blocker unless still gated

## Implementation Notes

- Per CIP process: do **not** create CIP-005F implementation tasks while 005F remains Proposed.
- Emukit ([CIP-0061](../../cip/cip0061.md) / REQ-0026) is out of scope for this close.
- If product decision is to Validate REQ-0024 with ParameterTree as temporary `nongoal` until after `0.1.0`, document that in REQ-0024 and the matrix — then this task can Close 005C earlier.

## Related

- CIP: 005C (umbrella), 005F (Wave 3)
- Req: 0024 (via CIP; do not reverse-link in frontmatter)

## Progress Updates

### 2026-12-13

Task created as CIP-005C backlog breakdown — sole remaining REQ-0024 Validated gate.

### 2026-12-13 (0.1.0 prep)

ParameterTree reclassified `nongoal` for the 0.1.0 cut; path APIs documented as the shipped parameter bar. PyPI publish still pending.

### 2026-12-13 (Completed)

CIP-005F Closed (#242–#244). Matrix row `ok`; REQ-0024 Validated; CIP-005C Closed (`compressed: false`).
