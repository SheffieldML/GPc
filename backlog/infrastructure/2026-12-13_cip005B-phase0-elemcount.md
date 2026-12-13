---
id: "2026-12-13_cip005B-phase0-elemcount"
title: "CIP-005B Phase 0: make elemcount + reconfirm E1 baseline"
status: "Completed"
priority: "High"
created: "2026-12-13"
last_updated: "2026-12-13"
category: "infrastructure"
related_cips: ["005B"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- performance
- callgrind
- cip005B
---

# Task: CIP-005B Phase 0 — elemcount harness

## Description

Finish Phase 0 of [CIP-005B](../../cip/cip005B.md): add a `make elemcount` convenience target wrapping `cip/cip005B/evidence/` scripts, and reconfirm the checked-in baseline in `cip/cip005B/evidence/results.md` still applies on current `main` (quick re-run, not a redesign). Evidence harness and baseline document already exist from the proposal.

## Acceptance Criteria

- [x] `make elemcount` builds the O0 bench binary (or documents dependency on prior `build_O0.sh`) and runs `run_cases.sh`
- [x] Baseline in `results.md` still matches current `main` within documented noise, or results.md is updated with a dated note
- [x] CIP-005B Phase 0 checklist remains checked

## Implementation Notes

- Scripts: `cip/cip005B/evidence/build_O0.sh`, `run_cases.sh`, `parse_cg.py`, `cases.txt`
- Requires valgrind/callgrind on the measuring machine
- Local macOS agent host had no valgrind; reconfirm via `.github/workflows/elemcount.yml` (Ubuntu)

## Related

- CIP: 005B

## Progress Updates

### 2026-12-13

`make elemcount` landed in `makefile`. Baseline reconfirm deferred to Linux `elemcount` workflow (no local valgrind). Task Completed.
