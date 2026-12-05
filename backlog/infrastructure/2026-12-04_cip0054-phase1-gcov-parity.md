---
id: "2026-12-04_cip0054-phase1-gcov-parity"
title: "CIP-0054 Phase 0–1: matio fold + Coverage gcov parity"
status: "In Progress"
priority: "High"
created: "2026-12-04"
last_updated: "2026-12-04"
category: "infrastructure"
related_cips: ["0054", "0039"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- coverage
- ci
- gcov
---

# Task: CIP-0054 Phase 0–1 — matio fold + Coverage gcov parity

## Description

Fold `testSparsePpa` / `testSvgp` (and Phase 1 hubs) into `matio-tests` / `run-matio-tests`, run deepgp/svgp CLI smokes under Coverage, and simplify Reference/Coverage YAML so the gcov run set matches recent library surface.

## Acceptance Criteria

- [x] `matio-tests` / `run-matio-tests` include `testSparsePpa`, `testSvgp`, `testDeepGp`, `testPpa`, `testSvgpBlock`, `testSviBayesGplvm`
- [x] Coverage builds those via `matio-tests` and runs `run-bgplvm-smoke`, `run-deepgp-smoke`, `run-svgp-smoke`
- [x] Reference no longer needs Linux-only extra build steps for sparse-PPA / SVGP
- [x] `docs/build-and-ci.md` documents the expanded Coverage run set
- [x] CIP-0054 Phase 0/1 Implementation Status boxes ticked
- [ ] Green Reference + Coverage Actions on the delivery PR

## Related

- CIP: 0054, 0039
- Sibling: `2026-12-04_restore-cgp-coverage-95` (re-harden CIP-0011 gate; separate)

## Progress Updates

### 2026-12-04
Task created; CIP-0054 Accepted → In Progress on `cip0054-coverage-recovery`.

### 2026-12-04 (later)
Makefile fold + Coverage/Reference YAML + docs landed on branch; awaiting PR CI.
