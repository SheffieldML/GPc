---
id: "2026-12-14_cip0064-phase2-hard-gate-memcheck"
title: "CIP-0064 Phase 2: hard ASan gate + optional memcheck"
status: "Completed"
priority: "Medium"
created: "2026-12-14"
last_updated: "2026-12-14"
category: "infrastructure"
related_cips: ["0064"]
owner: "Neil Lawrence"
dependencies: ["2026-12-14_cip0064-phase1-asan-soft-ci"]
tags:
- backlog
- ci
- sanitizers
- valgrind
- memory
- cip0064
---

# Task: CIP-0064 Phase 2 — hard gate + memcheck

## Description

Promote the ASan job to a hard merge gate once the gate set is green. Add a Valgrind memcheck workflow (schedule / `workflow_dispatch`) for a subset of binaries. Finish `docs/build-and-ci.md` compression notes and mark [CIP-0064](../../cip/cip0064.md) Closed when criteria are met.

## Acceptance Criteria

- [x] ASan gate hard-fails on definite leaks / ASan errors for the documented suite
- [x] Memcheck job exists (nightly or manual) with suppressions
- [x] Docs describe local and CI recipes
- [ ] CIP-0064 → Closed (`compressed` per docs update) — after Phase 2 PR merges green

## Implementation Notes

- Do not treat “still reachable” as failure by default
- Python extension ASan remains out of scope unless cheap

## Related

- CIP: 0064

## Progress Updates

### 2026-12-14

Task created Ready; blocked on Phase 1.

### 2026-12-14 (Completed)

Tier A/B soft jobs green on #256. Phase 2: drop `continue-on-error` on ASan jobs; add `memcheck-tests.yml` (weekly soft); update docs / gate list / CIP Implemented. Close CIP after the Phase 2 PR merges.
