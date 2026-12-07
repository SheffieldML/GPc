---
id: "2026-12-07_cip0057-python-docs"
title: "CIP-0057: Python façade + docs / tutorial"
status: "Completed"
priority: "Medium"
created: "2026-12-07"
last_updated: "2026-12-07"
completed_date: "2026-12-07"
category: "features"
related_cips: ["0057"]
owner: "Neil Lawrence"
dependencies: ["2026-12-07_cip0057-hmc-test"]
tags:
- backlog
- python
- documentation
- hmc
---

# Task: Python façade + docs / tutorial

## Description

Expose `gpc.inference.whitened_joint_hmc` (CSV-capable result). Update `docs/optimisers.md` and add a short tutorial contrasting ESS @ MAP \(\theta\) with joint whitened HMC. Refuse sparse / SVGP / DeepGP.

## Acceptance Criteria

- [x] Python API returns \(\boldsymbol\eta\), recovered \(\mathbf f\), \(\theta\), log density
- [x] Pytest covers happy path + refusals
- [x] Docs / tutorial cite CIP-0053 joint-vs-conditional table and CIP-0057

## Related

- CIP: 0057

## Progress Updates

### 2026-12-07 (Completed)
`whitened_joint_hmc` + `test_whitened_joint.py`; `docs/optimisers.md` and `docs/tutorials/whitened_joint_hmc.md`.

### 2026-12-07

Task created on Accept.
