---
id: "2026-12-13_cip005C-close-after-parametertree"
title: "CIP-005C: validate REQ-0024 and Close after CIP-005F"
status: "Ready"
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

[CIP-005C](../../cip/cip005C.md) Waves 1–2 and packaging (0055 / 0060 / 005A) are Closed. The only intentional **missing** matrix cell for [REQ-0024](../../requirements/req0024_gpy-116-full-equivalence.md) is `ParameterTree` / pytree ([CIP-005F](../../cip/cip005F.md)), gated on GPyc `0.1.0` and [CIP-005B](../../cip/cip005B.md) Part 4.

This task is the umbrella **close checklist**. It does **not** implement ParameterTree (that waits until CIP-005F is Accepted and gets its own backlog). It tracks the gate and the validation steps that Close 005C.

## Acceptance Criteria

- [ ] GPyc `0.1.0` released (or explicit maintainer waiver recorded on this task)
- [ ] CIP-005B Part 4 landed (contiguous leaves) — or 005F Accept records an alternate storage path
- [ ] CIP-005F Accepted → implementation backlog spawned → Closed
- [ ] Capability matrix: `ParameterTree` row → `ok` (or reclassified `nongoal` with REQ-0024 amendment)
- [ ] REQ-0024 acceptance criterion “Parameter API identity…” checked; status → Validated
- [ ] CIP-005C status → Closed (`compressed: false`); progress note points at 005F + matrix
- [ ] Teaching checklist / façade gaps no longer list ParameterTree as the sole product blocker unless still gated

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
