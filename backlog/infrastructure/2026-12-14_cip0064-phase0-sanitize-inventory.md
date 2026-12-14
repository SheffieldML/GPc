---
id: "2026-12-14_cip0064-phase0-sanitize-inventory"
title: "CIP-0064 Phase 0: SANITIZE makefile knob + ownership inventory"
status: "Completed"
priority: "High"
created: "2026-12-14"
last_updated: "2026-12-14"
category: "infrastructure"
related_cips: ["0064"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ci
- sanitizers
- memory
- cip0064
---

# Task: CIP-0064 Phase 0 — makefile knob + inventory

## Description

Land the local recipe for [CIP-0064](../../cip/cip0064.md): `SANITIZE=` flags in `make.linux` / `make.osx`, `.buildflags` awareness, suppression stubs, ownership inventory for remaining raw model pointers, and a documented Phase-1 gate binary list. Prove at least one small test binary builds and runs under ASan (Linux CI preferred; local macOS Homebrew GCC acceptable as a smoke).

## Acceptance Criteria

- [x] `make SANITIZE=address <target>` adds `-fsanitize=…` to compile and link without changing the default build
- [x] Switching `SANITIZE` rebuilds via `.buildflags` (LDFLAGS included in fingerprint)
- [x] `cip/cip0064/ownership-inventory.md` and `cip/cip0064/gate-binaries.md` exist
- [x] Suppression stubs under `tools/` for LSan / Valgrind
- [x] At least one gate binary runs clean under ASan (`testNdlutil` on macOS; LSan verify deferred to Linux CI)

## Implementation Notes

- Mirror the `COVERAGE=1` / `GPC_OPENMP=1` optional-flag pattern
- Do not hard-gate CI in this phase

## Related

- CIP: 0064

## Progress Updates

### 2026-12-14

Task created In Progress with CIP Accept; implementation started on `cip0064-asan-memcheck`.

### 2026-12-14 (complete)

`SANITIZE=` in `make.linux` / `make.osx`; inventory + gate list + suppressions; docs note. Local smoke: `USE_MATIO=1 SANITIZE=address testNdlutil` green under ASan (`detect_leaks=0` on macOS). Task Completed.
