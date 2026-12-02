---
id: "2026-12-02_cip0049-phase1-neutrality"
title: "CIP-0049 Phase 1: neutrality at a converged collapsed solution"
status: "Completed"
priority: "High"
created: "2026-12-02"
last_updated: "2026-12-02"
category: "features"
related_cips: ["0049", "0046"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- cip0049
- neutrality
- dtcvar
---

# Task: CIP-0049 Phase 1 neutrality

## Description

At a converged CIP-0046 collapsed DTCVAR solution, apply `merge_respawn` and `merge_split` once, re-optimise, and compare training and test NLL to a matched `no_move` continuation.

## Acceptance Criteria

- [x] Harness `phase1_neutrality.py` with paired replicates and committed `phase1_log.csv`
- [x] Per seed, median Δtrain and Δtest vs `no_move` no worse than +9 nats
- [x] Pytest covers raw snapshot restore and forced-pair move application
- [x] CIP-0049 Implementation Status updated

## Progress Updates

### 2026-12-02

Gate PASS on `spgp1d_clean` and `synth_4d_clean`. `merge_split` on `spgp1d_clean` seed 7 improves by median 11.6 nats (stuck-basin rescue, same as CIP-0046); test NLL change stays within 0.03.
