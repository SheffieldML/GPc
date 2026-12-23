---
id: "2026-12-23_cip0066-lq-performance"
title: "Bring gpc lq sparse path inside 1.3x of GPy 1.20 lq (unblocks GPyc 0.2.0)"
status: "Proposed"
priority: "High"
created: "2026-12-23"
last_updated: "2026-12-23"
category: "features"
related_cips: ["0066", "001B", "0013"]
owner: "Neil Lawrence"
dependencies: ["2026-12-22_cip0066-phase1-lq-benchmark-gate"]
tags:
- backlog
- sparse
- lq
- performance
- "1.20"
---

# Task: Bring gpc lq sparse path inside 1.3x of GPy 1.20 lq

> **Note**: Backlog tasks are DOING the work defined in CIPs (HOW).  
> Use `related_cips` to link to CIPs. Don't link directly to requirements (bottom-up pattern).

## Description

CIP-0066 Phase 1 (2026-12-23, provisional) found `gpc` `lq` at 1.95× GPy 1.20 `lq` for VarDTC and 1.26–1.64× for FITC on the CIP-0013 protocol (N=10k, M=200, one thread). `gpc` `lq` is 3–4× slower than `gpc` `stable`, while GPy's `lq` costs only 1.2–1.5× its own `stable`, so the gap is in `gpc`'s LQ implementation (CIP-001B). CIP-0066 blocks GPyc 0.2.0 until this is fixed or REQ-0007's bar is revised explicitly.

## Acceptance Criteria

- [ ] Profile `gpc` `lq` VarDTC and FITC at N=10k, M=200 and attribute time to the forward LQ of `[I, A]`, explicit Q formation, and the `lqAdjoint` backward pass
- [ ] Compare against GPy's LQ path (GPy CIP-0013) to find the algorithmic difference (for example, whether GPy forms Q or uses implicit reflectors)
- [ ] `gpc lq / GPy 1.20 lq` ≤ 1.3× for both VarDTC and FITC on the CIP-0013 protocol, AC power, recorded under `bench/cip0066_lq/`
- [ ] Likelihood gate still passes; `numerical_stability/` still passes for `lq`; `checkGradients` unchanged
- [ ] Or, if the bar cannot be met: a recorded decision in CIP-0066 to revise REQ-0007's bar or to keep `stable` as the default

## Implementation Notes

Keep the work in LAPACK calls (`dgelqf`, `dormlq`, `dtrsm`) rather than hand-rolled loops. Explicit Q (M×(M+N)) formation for `lqAdjoint` is the first suspect for the extra cost over StableFactor.

## Related

- CIP: 0066, 001B, 0013
- Documentation: `bench/cip0066_lq/README.md`, `CLQAdjoint.h`

## Progress Updates

### 2026-12-23

Task created with Proposed status from the CIP-0066 Phase 1 gate failure.
