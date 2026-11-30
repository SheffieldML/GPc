---
id: "2026-11-30_cip004A-phase6-remaining-ode"
title: "CIP-004A Phase 6: Implement remaining ODE kernels (ODE_UY, ODE_UYC, ODE_st, ODE_t)"
status: "Completed"
priority: "Low"
created: "2026-11-30"
last_updated: "2026-11-30"
category: "features"
related_cips: ["004A"]
owner: "Neil Lawrence"
dependencies: []
tags:
- backlog
- kernels
- gpy
- ode
- cip004A
---

# Task: CIP-004A Phase 6 — Remaining ODE Kernels (`ODE_UY`, `ODE_UYC`, `ODE_st`, `ODE_t`)

## Description

Implement Phase 6 of CIP-004A: the four remaining GPy ODE kernels (`ODE_UY`, `ODE_UYC`, `ODE_st`, `ODE_t`) in C++, stream serialisation, CIP-0014 paths, and `gpc.kern`.

## Acceptance Criteria

- [ ] `COdeUyKern` (`odeuy`), `COdeUycKern` (`odeuyc`), `COdeStKern` (`odest`), and `COdeTKern` (`odet`) implemented in C++ with `checkGradients` and stream round-trip tests
- [ ] Exposed in `gpc.kern` as `ODE_UY`, `ODE_UYC`, `ODE_st`, `ODE_t`
- [ ] Parity tests verified against GPy `v1.16.0rc2` (documenting any upstream GPy bugs where the exact mathematical definition differs)

## Implementation Notes

- Reference implementations in GPy `ODE_UY.py`, `ODE_UYC.py`, `ODE_st.py`, `ODE_t.py`.
- `EQ_ODE1` (`Sim`) and `EQ_ODE2` (`Lfm`) are already implemented under CIP-0048.

## Related

- CIP: 004A

## Progress Updates

### 2026-11-30

Task created from accepted CIP-004A.
