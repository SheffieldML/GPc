---
id: "2026-12-30_cip0064-commands-and-python"
title: "CIP-0064: Check the commands and the Python package for leaks"
status: "Completed"
priority: "Medium"
created: "2026-12-30"
last_updated: "2026-12-31"
category: "infrastructure"
related_cips: ["0064"]
owner: "Neil Lawrence"
dependencies: ["2026-12-14_cip0064-tier-b-asan"]
tags:
- backlog
- ci
- sanitizers
- memory
- cip0064
---

# Task: CIP-0064: Check the commands and the Python package for leaks

## Description

The ASan gate runs C++ test binaries only. It missed kernels lost by `svgp learn` on every run and by the Python `CSvgp` and `SVGP` for every model. Extend the gate to the commands and to the Python model classes, and fix what it finds.

## Acceptance Criteria

- [x] `svgp`, `deepgp` and `bgplvm` smoke scripts run under ASan in CI
- [x] Every `gpc` model class is checked, on Linux in CI and locally on macOS
- [x] The Python check fails if it cannot see memory lost on purpose
- [x] Leaks found are fixed, not suppressed
- [x] Both jobs pass on Ubuntu

## Related

- CIP: 0064

## Progress Updates

### 2026-12-30

Probing on macOS found leaks in `GPLVM`, `BayesianGPLVM`, `MRD`, `DeepGPLVM` and `IVM`, and in `bgplvm` kernels. All are fixed. `CPpa` has the same pattern as `CIvm` had (`M`, `L`, `Linv`) and is not covered: `ppa` has no smoke script and no Python class.

### 2026-12-31

Both jobs pass on Ubuntu: `asan-tier-c` in about 4 minutes and `asan-python` in about 12. The Python job saw the memory lost on purpose and found no leaks in the 17 model classes.
