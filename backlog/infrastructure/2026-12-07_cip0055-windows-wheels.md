---
id: "2026-12-07_cip0055-windows-wheels"
title: "CIP-0055: Windows binary wheels (cibuildwheel + DLL repair)"
status: "In Progress"
priority: "Medium"
created: "2026-12-07"
last_updated: "2026-12-12"
category: "infrastructure"
related_cips: ["0055"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- windows
- wheels
- packaging
- cip0055
---

# Task: CIP-0055 Windows binary wheels

> Spawned when [CIP-0055](../../cip/cip0055.md) is Accepted. Drafted alongside CIP-002C trim-close so the deferred Phase D has a tracked home.

## Description

Add cibuildwheel Windows builds for `GPyc` / `import gpc`, repairing OpenBLAS and Fortran runtime DLLs into the wheel so a clean Windows venv needs no MSVC/ifx/OpenBLAS install. Build on the CIP-002B MSVC+ifx+OpenBLAS CMake path.

## Acceptance Criteria

- [ ] Windows cibuildwheel job produces a wheel on Actions
- [ ] Repaired wheel imports in a clean venv without system OpenBLAS on `PATH`
- [ ] `smoke_installed_gpc.py` (or equivalent) passes on Windows
- [ ] `python/README.md` / `docs/build-and-ci.md` document Windows wheel install
- [ ] Artefacts fold into publish / TestPyPI path

## Implementation Notes

Blocked on Accept of CIP-0055. Soft-gate first; align with Unix wheels.yml patterns.

## Related

- CIP: 0055
- Prior: [CIP-002C](../../cip/cip002C.md) Phase D deferred; [CIP-002B](../../cip/cip002B.md)

## Progress Updates

### 2026-12-12

CIP-0055 Accepted (CIP-005C Wave 4). Soft-gated Windows cibuildwheel job + delvewheel repair scaffold landed. Remaining: green Actions wheel, clean-venv smoke, publish-path docs, then Close CIP-0055.

### 2026-12-07

Task created Proposed with CIP-0055 (Proposed). Do not start until CIP Accepted.
