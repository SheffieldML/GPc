---
id: "2026-12-27_coverage-smokes-uninstrumented"
title: "Coverage job runs the CLI smokes on uninstrumented binaries"
status: "Completed"
priority: "Medium"
created: "2026-12-27"
last_updated: "2026-12-28"
category: "bugs"
related_cips: ["0054"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ci
- coverage
- cli
---

# Task: Coverage job runs the CLI smokes on uninstrumented binaries

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

`.github/workflows/coverage.yml` builds with `USE_MATIO=1 COVERAGE=1 CHECKS=full`, then calls `make run-bgplvm-smoke`, `run-deepgp-smoke` and `run-svgp-smoke` without those flags. Since the `.buildflags` stamp was added (7774c56, 2026-11-27), a change of flags rebuilds every object, so the smokes run on binaries compiled without `--coverage`. The step passes, but `bgplvm.cpp`, `deepgp.cpp` and `svgp.cpp` get no coverage from it. Found when Codecov reported 0% patch coverage on PR 287, whose CLI lines the `svgp` smoke does run.

## Acceptance Criteria

- [x] The smoke step passes the same flags as the build step, so nothing is recompiled between them
- [x] All three smokes pass on an instrumented build
- [x] Codecov shows non-zero coverage for `svgp.cpp`, `bgplvm.cpp` and `deepgp.cpp`

## Related

- CIP: 0054
- PRs: SheffieldML/GPc 287

## Progress Updates

### 2026-12-27

Task created. The workflow fix is on branch `svgp-natgrad-linalg-surfaces`.

### 2026-12-28

Completed. PR 287 is merged. Its coverage run reports line coverage of 73.2% for `svgp.cpp`, 74.8% for `bgplvm.cpp` and 67.0% for `deepgp.cpp`, and `codecov/patch` passes.
