---
id: "2026-12-15_cip0065-python-facade"
title: "CIP-0065: Python DeepGPLVM façade"
status: "Completed"
priority: "High"
created: "2026-12-15"
last_updated: "2026-12-15"
category: "features"
related_cips: ["0065"]
owner: "Neil Lawrence"
dependencies: ["2026-12-15_cip0065-cdeepgplvm-core"]
tags:
- backlog
- deepgp
- python
- cip0065
---

# Task: Python DeepGPLVM façade

## Description

Expose `gpc.models.DeepGPLVM` over `CDeepGplvm` with construct, optimize (including staged), latent means, ARD scales, and ELBO/objective. Add Python tests.

## Acceptance Criteria

- [x] Façade importable as `gpc.models.DeepGPLVM`
- [x] Staged and joint optimise paths work on a tiny synthetic hierarchy
- [x] Latent means and per-layer ARD readable
- [x] Pytest coverage for construct / optimize / elbo

## Related

- CIP: 0065

## Progress Updates

### 2026-12-15
Task created; blocked on native core.

### 2026-12-15 (done)
`PyDeepGplvm` + `gpc.models.DeepGPLVM`; `pytest tests/test_deepgplvm_facade.py` green (2 passed).
