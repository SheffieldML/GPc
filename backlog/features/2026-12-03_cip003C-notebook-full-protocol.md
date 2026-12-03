---
id: "2026-12-03_cip003C-notebook-full-protocol"
title: "CIP-003C follow-on: remove deepgp-mlp notebook workarounds and full-protocol run"
status: "Proposed"
priority: "Medium"
created: "2026-12-03"
last_updated: "2026-12-03"
category: "features"
related_cips: ["003C", "003D"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- cip003C
- deepgp
- notebooks
---

# Task: deepgp-mlp notebook full-protocol re-run

## Description

CIP-003C closed after the GPc-side defect and façade gaps landed (`#154`, `#158`) and Hermite on `DeepGP` arrived via [CIP-003D](../../cip/cip003D.md). The remaining CIP-003C plan items live in the external `deepgp-mlp` notebooks: remove the retry workaround in `notebooks/common.py`, expose Hermite where notebooks 03/05 still say it is unavailable, re-run with `DGP_FAST=0`, and compare with the paper numbers.

## Acceptance Criteria

- [ ] Retry workaround removed from `deepgp-mlp/notebooks/common.py`
- [ ] Notebooks 03 and 05 updated for `inducing='hermite'` where relevant
- [ ] Full-protocol (`DGP_FAST=0`) run recorded against the paper figures
- [ ] Power / protein / year data path documented (`pods` or local fetch) if those rows are restored

## Related

- CIP: 003C, 003D
- PRs: `#154`, `#158`, `#156`/`#157`

## Progress Updates

### 2026-12-03
Task created when CIP-003C Closed; GPc code path complete, notebook protocol still open outside this repo.
