---
id: "2026-12-07_cip0057-python-docs"
title: "CIP-0057: Python façade + docs / tutorial"
status: "Ready"
priority: "Medium"
created: "2026-12-07"
last_updated: "2026-12-07"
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

- [ ] Python API returns \(\boldsymbol\eta\), recovered \(\mathbf f\), \(\theta\), log density
- [ ] Pytest covers happy path + refusals
- [ ] Docs / tutorial cite CIP-0053 joint-vs-conditional table and CIP-0057

## Related

- CIP: 0057

## Progress Updates

### 2026-12-07

Task created on Accept.
