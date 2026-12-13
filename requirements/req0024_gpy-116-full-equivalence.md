---
id: "0024"
title: "gpc recreates every GPy 1.16 modelling capability with GPy-shaped APIs"
status: "Validated"
priority: "High"
created: "2026-12-12"
last_updated: "2026-12-13"
related_tenets: ["ecosystem-interoperability", "compose-through-interfaces", "flexibility-with-performance", "assert-and-verify"]
stakeholders: ["GPy users", "modellers", "teachers", "maintainers"]
tags: ["gpy", "python", "facade", "parity", "1.16", "api"]
---

# REQ-0024: `gpc` recreates every GPy 1.16 modelling capability with GPy-shaped APIs

## Description

Users who know GPy **1.16.0** can recreate every public modelling capability from the `gpc` façade with GPy-shaped entry points (constructors, method names, module layout, train / predict / sample recipes). Parameter access targets GPy’s **post-`paramz`** destination (path / `ParameterTree` / pytree ergonomics), not a clone of the legacy `Parameterized` / `IndexOperations` graph.

This elevates [REQ-000E](./req000E_gpy-facing-python-facade.md) (keep **Implemented** as the original documented subset). REQ-0024 owns the **full** GPy 1.16 capability bar. Acceptance is driven by a living **capability matrix** ([docs/gpy-116-capability-matrix.md](../docs/gpy-116-capability-matrix.md)): every public GPy 1.16 modelling surface maps to C++ / `gpc` / parity test / notebook, with zero “missing” cells except documented intentional non-goals.

**Why this matters.** Interoperate With the GP Ecosystem means GPy 1.16 users can migrate without losing modelling routes. Compose Through Interfaces keeps new surfaces as thin clients of `CKern` / `CNoise` / `CGp` / related entry points. Flexibility Without a Performance Tax forbids putting Python in the SCG / kernel hot path. Assert Invariants requires parity tests against GPy 1.16.0 (or native gold standards) within documented tolerances.

**Who benefits.** GPy porters; teachers moving notebooks to GPyc; maintainers tracking remaining holes in one matrix.

## Acceptance Criteria

- [x] A capability matrix lists GPy 1.16.0 public modelling surfaces (`GPy.models`, `GPy.kern`, `GPy.likelihoods`, `GPy.inference`, classification / sparse / latent / sampling) with columns for C++ ownership, `gpc` entry point, parity test, and teaching notebook
- [x] Every matrix row is either **green** (usable construct / train / predict or sample path) or an explicit **non-goal** with rationale
- [x] Sparse EP / EPDTC classification works from `gpc` (Wave 1)
- [x] IVM is reachable from `gpc` for the native active-set classifier path (Wave 1)
- [x] Remaining Wave-2 modelling gaps (SVI BGPLVM façade, Hensman `SVGP` naming, EP/Laplace knobs, multi-class ESS, public-name audit) are closed or non-goaled
- [x] Path get/set / ties / façade sugar ship in GPyc **0.1.0** (CIP-0014 / 0050); no `paramz` clone
- [x] Parameter API identity aligns with post-`paramz` `ParameterTree` / pytree (Wave 3 / [CIP-005F](../cip/cip005F.md) Closed): `gpc.core.ParameterTree` snapshot façade; not a `paramz` clone
- [x] Windows `pip install GPyc` needs no local maths toolchain ([CIP-0055](../cip/cip0055.md)) or is non-goaled with an explicit matrix row
- [x] Automated checks pin GPy **1.16.0** (or document native equivalence) within `ndlutil::MATCHTOL` or documented Monte Carlo bands ([REQ-0025](./req0025_release-validation-suite.md) / [CIP-0060](../cip/cip0060.md))
- [x] Non-goals: cloning `paramz` / `Parameterized` / regex-`IndexOperations`; bit-identical numerics; replacing native CLI as primary share format ([REQ-0009](./req0009_gpy-tutorial-parity-native.md)); putting Python allocations inside objective / gradient / kernel `compute`

## Notes (Optional)

HOW is the umbrella [CIP-005C](../cip/cip005C.md) and child CIPs (005D sparse EP, 005E IVM, 005F ParameterTree, plus Wave-2 backlog and [CIP-005A](../cip/cip005A.md) / [CIP-0055](../cip/cip0055.md)). GPyc **0.1.0** covers the modelling bar; ParameterTree shipped after the cut ([CIP-005F](../cip/cip005F.md) Closed). Living matrix: [docs/gpy-116-capability-matrix.md](../docs/gpy-116-capability-matrix.md).

## References

- **Related Tenets**: ecosystem-interoperability, compose-through-interfaces, flexibility-with-performance, assert-and-verify
- **External Links**: [GPy 1.16.0 release](https://github.com/SheffieldML/GPy/releases/tag/v1.16.0); GPy CIP-0017 ParameterTree (1.20 line)

## Progress Updates

### 2026-12-13 (Validated)

CIP-005F Closed. `gpc.core.ParameterTree` is the post-`paramz` snapshot surface; `paramz` graphs remain nongoal. CIP-005C Closed. Status → Validated.

### 2026-12-13 (GPyc 0.1.0)

First numbered release prep: modelling matrix green for 0.1.0 with ParameterTree documented as post-release (`nongoal` until CIP-005F). Path APIs satisfy the 0.1.0 parameter bar; Wave 3 criterion remains open for Validated.

### 2026-12-12 (Waves 1–4 scaffold)
Wave 1 Closed (CIP-005D/005E). Wave 2 landed (SVGP Hensman rename, SVI BGPLVM, EP/Laplace knobs, CIP-005A Accepted, name-audit backlog). Wave 3 CIP-005F Proposed (gated on CIP-005B / `0.1.0`). Wave 4: CIP-0055 Accepted with soft-gated Windows cibuildwheel + teaching examples. Remaining for Validated: CIP-005A implementation, CIP-0055 Close (green Win wheel), CIP-005F after 005B Part 4.

### 2026-12-12 (release gate + product closes)
CIP-0055 Closed; CIP-005A Closed (multi-class ESS); public-name audit Completed; [REQ-0025](./req0025_release-validation-suite.md) Validated via [CIP-0060](../cip/cip0060.md). Remaining intentional gap for REQ-0024 Validated: [CIP-005F](../cip/cip005F.md) ParameterTree (after CIP-005B / `0.1.0`).

### 2026-12-12
Requirement created from the GPy 1.16 full-equivalence delivery plan. Status → In Progress with CIP-005C Accepted and Wave 1 CIPs spawned.
