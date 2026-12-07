---
id: "2026-12-07_cmake-openblas-discoverability"
title: "Document CMake OpenBLAS / CTest discoverability for ESS tests"
status: "Proposed"
priority: "Low"
created: "2026-12-07"
last_updated: "2026-12-07"
category: "documentation"
related_cips: ["0021", "0053"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- cmake
- openblas
- documentation
---

# Task: Document CMake OpenBLAS / CTest discoverability for ESS tests

## Description

Post-CIP-0053 review incorrectly concluded CMake had no `testEss` target. The target exists in `cmake/GpcTests.cmake`; configure still fails without OpenBLAS on `CMAKE_PREFIX_PATH`, and CTest is easy to miss versus `make testEss`. Tighten `docs/build-and-ci.md` (and README CMake blurb) with a copy-paste macOS/Ubuntu CMake+CTest recipe that builds and runs `testEss` / matio-adjacent unit tests.

## Acceptance Criteria

- [ ] Docs show `CMAKE_PREFIX_PATH` OpenBLAS examples (Homebrew + apt)
- [ ] Docs name `testEss` as a CTest target and keep `make testEss` as the blessed fast path
- [ ] Note that stale CMakeCache after missing deps needs a clean reconfigure

## Related

- CIP: 0021, 0053

## Progress Updates

### 2026-12-07

Task created from close-out review build note.
