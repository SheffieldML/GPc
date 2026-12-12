---
id: "2026-12-12_cip0060-release-validation"
title: "CIP-0060: Implement GPyc release_validation suite"
status: "Completed"
priority: "High"
created: "2026-12-12"
last_updated: "2026-12-12"
category: "features"
related_cips: ["0060"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- release
- validation
- cip0060
---

# Task: CIP-0060 release_validation suite

## Description

Implement idioms, capability-matrix CI checker, persistence gate, pytest `release` marker, and soft-gated Actions workflow for [CIP-0060](../../cip/cip0060.md) / [REQ-0025](../../requirements/req0025_release-validation-suite.md).

## Acceptance Criteria

- [x] `python/release_validation/` idioms for core matrix families
- [x] `python/scripts/check_capability_matrix.py`
- [x] Persistence tests under `release` marker
- [x] Soft-gated `.github/workflows/release-validation.yml`
- [x] Wheel `test-command` includes matrix check + `-m release`

## Progress Updates

### 2026-12-12
Completed with CIP-0060 implementation.
