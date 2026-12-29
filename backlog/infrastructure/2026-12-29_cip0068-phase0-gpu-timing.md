---
id: "2026-12-29_cip0068-phase0-gpu-timing"
title: "CIP-0068 Phase 0 (optional): time the stages on a GPU"
status: "Proposed"
priority: "Low"
created: "2026-12-29"
last_updated: "2026-12-29"
category: "infrastructure"
related_cips: ["0068"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- precision
- gpu
---

# Task: CIP-0068 Phase 0 (optional): time the stages on a GPU

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

Time the four stages in FP32 and FP64 on one available GPU, from Python, including transfers. It informs REQ-0016 and adds no GPU code to the library.

## Acceptance Criteria

- [ ] Stage timings in both precisions, with and without transfers
- [ ] Device, driver and library versions recorded under `bench/`

## Implementation Notes

Needs a machine with a GPU library installed. Apple GPUs have no FP64, so a comparison of the two needs another device.

## Related

- CIP: 0068

## Progress Updates

### 2026-12-29

Task created on acceptance of CIP-0068.

No GPU library was available on the M2 used for Phase 0, so nothing was timed.
