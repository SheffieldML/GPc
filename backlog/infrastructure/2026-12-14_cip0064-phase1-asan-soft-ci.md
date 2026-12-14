---
id: "2026-12-14_cip0064-phase1-asan-soft-ci"
title: "CIP-0064 Phase 1: soft-gated ASan CI workflow"
status: "Completed"
priority: "High"
created: "2026-12-14"
last_updated: "2026-12-14"
category: "infrastructure"
related_cips: ["0064"]
owner: "Neil Lawrence"
dependencies: ["2026-12-14_cip0064-phase0-sanitize-inventory"]
tags:
- backlog
- ci
- sanitizers
- memory
- cip0064
---

# Task: CIP-0064 Phase 1 — soft ASan CI

## Description

Add `.github/workflows/asan-tests.yml` on Ubuntu: rebuild the Phase-0 gate binary set with `SANITIZE=address`, run them with LSan enabled, `continue-on-error: true` (soft gate). Fix definite leaks that block a useful baseline; suppress only intentional process-lifetime objects.

## Acceptance Criteria

- [x] Workflow builds and runs the documented gate set under ASan
- [x] Soft-gated (`continue-on-error` or equivalent) until Phase 2
- [x] Suppressions documented; no blanket ignore of GPc definite leaks
- [x] Brief note in `docs/build-and-ci.md` for the soft job

## Implementation Notes

- Reuse `scripts/ci_apt_install.sh` patterns from `reference-tests.yml`
- `ASAN_OPTIONS` / `LSAN_OPTIONS` with `exitcode=1` / `detect_leaks=1`

## Related

- CIP: 0064

## Progress Updates

### 2026-12-14

Task created Ready; blocked on Phase 0.

### 2026-12-14 (unblocked)

Phase 0 Completed. Status → In Progress; soft ASan workflow next.

### 2026-12-14 (complete)

Landed `.github/workflows/asan-tests.yml` (Ubuntu Tier A, `continue-on-error`, LSan suppressions). Docs updated. Task Completed.
