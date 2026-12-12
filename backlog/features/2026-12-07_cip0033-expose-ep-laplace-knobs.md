---
id: "2026-12-07_cip0033-expose-ep-laplace-knobs"
title: "Expose EP eta/delta and Laplace knobs on CGp / Python"
status: "Completed"
priority: "Low"
created: "2026-12-07"
last_updated: "2026-12-12"
category: "features"
related_cips: ["0033", "005C"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- ep
- laplace
- api
- gpy
---

# Task: Expose EP eta/delta and Laplace knobs on CGp / Python

## Description

`CEpInference` already has power-EP `setEta` and damping `setDelta`; Laplace has tolerance / jitter. None are reachable through `CGp` or `gpc` without driving the inference engine with \(K\) directly. Expose thin setters/getters on `CGp` and the Python façade so CIP-0058-style studies can sweep EP variants.

## Acceptance Criteria

- [x] `CGp` setters/getters for EP \(\eta\), \(\delta\), and documented Laplace knobs
- [x] Python bindings + smoke tests
- [x] Docs note defaults match today’s behaviour

## Related

- CIP: 0033 (residue)
- Related: 0058, 0059

## Progress Updates

### 2026-12-07

Task created from CIP-0053 close-out review (not in CIP-0058/0059 first delivery).

### 2026-12-12

Completed as part of CIP-005C Wave 2. Added getters to `CLaplaceInference`, individual setters/getters on `CGp`, pybind11 bindings on `PyGPClassification` for `ep_eta`, `ep_delta`, `laplace_tol`, `laplace_jitter`, `laplace_max_iters`. Tests in `test_gp_classification.py` pass.
