---
author: "Neil Lawrence"
created: "2026-12-12"
id: "005C"
last_updated: "2026-12-23"
status: "Closed"
compressed: true
related_requirements: ["0024", "000E", "0008", "0019"]
related_cips: ["001D", "0033", "0036", "0050", "0055", "005A", "005B", "005D", "005E", "005F"]
tags:
- cip
- gpy
- parity
- python
- facade
- programme
title: "GPy 1.16 full equivalence programme via gpc"
---

# CIP-005C: GPy 1.16 full equivalence programme via `gpc`

> CIPs describe HOW to achieve requirements (WHAT). This umbrella CIP implements [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md): full GPy **1.16.0** modelling equivalence through `gpc` with GPy-shaped APIs, while parameter access targets GPy’s post-`paramz` `ParameterTree` / pytree destination (not a paramz clone).

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work (2026-12-12; plan execution)
- [x] In Progress - Actively being implemented
- [x] Implemented - Waves 1–4 + CIP-005F on `main`
- [x] Closed - Verified and complete (compressed 2026-12-23)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

GPyc **`0.1.0`** covers GPy `v1.16.0` modelling with path-based parameters. This programme elevates the façade bar from “documented subset” ([REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)) to **full capability + GPy-shaped APIs**; post-`paramz` `ParameterTree` ([CIP-005F](./cip005F.md)) is Closed.

**Waves**

1. Classifier parity — sparse EP/EPDTC ([CIP-005D](./cip005D.md)) + IVM façade ([CIP-005E](./cip005E.md))
2. Remaining modelling / naming gaps (SVI BGPLVM, Hensman `SVGP` rename, EP/Laplace knobs, [CIP-005A](./cip005A.md), public-name audit)
3. Post-`paramz` ParameterTree API ([CIP-005F](./cip005F.md); storage prerequisite [CIP-005B](./cip005B.md) Part 4 after GPyc `0.1.0`)
4. Packaging / teaching / matrix validation ([CIP-0055](./cip0055.md), notebooks, REQ-0024 Validated)

Living matrix: [docs/gpy-116-capability-matrix.md](../docs/gpy-116-capability-matrix.md).

## Motivation

- **Interoperate With the GP Ecosystem**: GPy 1.16 users migrate without losing routes.
- **Compose Through Interfaces**: New surfaces wrap existing C++ contracts.
- **Assert Invariants and Verify Against Reference**: Matrix rows need parity tests vs GPy 1.16.0 or native gold standards.
- **Flexibility Without a Performance Tax**: No Python in SCG / kernel hot paths; no paramz clone.

## Detailed Description

### Locked decisions

1. **Bar:** API-shaped equivalence for every GPy 1.16 modelling capability.
2. **Parameters:** Path / `ParameterTree` / pytree (CIP-0050 ties; CIP-005B leaf schema; CIP-005F façade). Attribute sugar only as wrappers over paths/trees.
3. **Wave 1 first:** Sparse EP/EPDTC + IVM façade.

### Non-goals

- Cloning `paramz` / `Parameterized` / regex `IndexOperations`.
- Bit-identical numerics.
- Replacing native CLI as primary share format ([REQ-0009](../requirements/req0009_gpy-tutorial-parity-native.md)).
- [CIP-0056](./cip0056.md) sparse LQ ≤1.3× (performance, not capability) — adjacent only.

## Implementation Plan

1. Phase 0: REQ-0024 + this CIP + capability matrix scaffold.
2. Wave 1: Accept and implement CIP-005D / CIP-005E.
3. Wave 2: Execute Ready backlog and accept CIP-005A; SVGP rename; name audit.
4. Wave 3: Draft CIP-005F; implement after CIP-005B Part 4 / `0.1.0`.
5. Wave 4: CIP-0055 Windows wheels; notebook ports; REQ-0024 Validated when matrix is green.

## Backward Compatibility

- Additive façades and sparse EP enablement. Collapsed `SVGP` DTCVAR alias gets a deprecation path when Hensman naming lands (Wave 2).
- Path APIs unchanged; ParameterTree is additive.

## Testing Strategy

- Per child CIP: `checkGradients` and/or GPy 1.16.0 parity within `MATCHTOL` (or documented MC bands).
- Capability matrix CI check (fail unmapped public names without a non-goal row) — Wave 4.

## Related Requirements

- [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md) (primary)
- [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md), [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md), [REQ-0019](../requirements/req0019_nonconjugate-inference-ep-laplace.md)

## Implementation Status

- [x] Phase 0: REQ-0024 + CIP-005C + capability matrix scaffold
- [x] Wave 1: CIP-005D sparse EP + CIP-005E IVM Closed
- [x] Wave 2: modelling / naming gaps Closed (EP/Laplace knobs, SVGP rename, SVI BGPLVM, CIP-005A accepted, name-audit backlog)
- [x] Wave 3: CIP-005F ParameterTree **Closed** (#242–#244)
- [x] Wave 4: CIP-0055 Accepted + Windows soft-gate scaffold + teaching examples
- [x] CIP-0055 Closed (hard-gated Windows wheels + publish path; 2026-12-12)
- [x] CIP-005A Closed (multi-class ESS; 2026-12-12)
- [x] Backlog breakdown for remaining close-out (2026-12-13)
- [x] GPyc **0.1.0** doc/version prep (ParameterTree matrix row → `nongoal` / post-release; 2026-12-13)
- [x] CIP-005F Closed → REQ-0024 ParameterTree criterion; Close this CIP

## Progress Updates

### 2026-12-13 (Closed)

CIP-005F Closed (`gpc.core.ParameterTree`, #242–#244). REQ-0024 ParameterTree criterion checked; capability-matrix row `ok`. This CIP Closed (`compressed: false`). Emukit / CIP-0061 remains out of scope.

### 2026-12-13 (0.1.0 release prep)

Version bumped to `0.1.0`. Capability matrix: ParameterTree is **nongoal for 0.1.0** (path APIs ship; CIP-005F after release). Root / `python/README` / façade gaps retitled. Publishing still needs TestPyPI smoke → GitHub Release → PyPI (maintainer).

### 2026-12-13 (backlog breakdown)

Waves 1–4 child CIPs are Closed except Wave 3 ([CIP-005F](./cip005F.md) still Proposed / gated). Spawned Ready backlog:

| Task | Purpose |
|---|---|
| [2026-12-13_cip005C-refresh-tutorial-checklist](../backlog/documentation/2026-12-13_cip005C-refresh-tutorial-checklist.md) | Wave 4: checklist + matrix teaching row — **Completed** |
| [2026-12-13_cip005C-fill-thin-notebook-cells](../backlog/documentation/2026-12-13_cip005C-fill-thin-notebook-cells.md) | Wave 4: thin Notebook cells for Wave 1–2 surfaces — **Completed** |
| [2026-12-13_cip005C-close-after-parametertree](../backlog/features/2026-12-13_cip005C-close-after-parametertree.md) | Gate: Accept/Close 005F → REQ-0024 Validated → Close 005C |

No CIP-005F implementation tasks yet (CIP still Proposed). Public-name audit already Completed.

### 2026-12-12 (CIP-005A / CIP-0060)
CIP-005A and CIP-0060 **Closed** on the release-validation branch. REQ-0024 / this CIP still wait on [CIP-005F](./cip005F.md) (ParameterTree).

### 2026-12-12 (CIP-0055 Closed)
Windows wheels green on main (Wheels #239); hard-gated `wheels.yml`; `publish-wheels.yml` builds `windows-2022`; CIP-0055 **Closed**.

### 2026-12-12 (Wave 3–4)
CIP-005F remains Proposed (gated). CIP-0055 Accepted; `wheels.yml` / `pyproject.toml` Windows soft-gate + delvewheel; examples `sparse_ep_classification.py` / `ivm_unitsquare.py`. REQ-0024 stays In Progress until remaining matrix rows close.

### 2026-12-12
Proposed from delivery plan; Accepted immediately for plan execution. Spawned CIP-005D, CIP-005E, CIP-005F.

## References

- GPy 1.16.0 release; GPy `EPDTC`; GPy CIP-0017 ParameterTree
- [docs/python-facade.md](../docs/python-facade.md) (gaps view)

### 2026-12-12 (Wave 2 land)

Wave 2 complete:
- **EP/Laplace knobs**: Added `ep_eta`, `ep_delta` on `GPClassification` (via `CGp` ↔ `CEpInference`); added `laplace_tol`, `laplace_jitter`, `laplace_max_iters` (via `CGp` ↔ `CLaplaceInference`). Tests in `test_gp_classification.py` pass.
- **SVGP rename**: `gpc.models.SVGP` now subclasses `CSvgp` (Hensman uncollapsed); passing `approx=` raises `FutureWarning` and delegates to old path. Tests in `test_csvgp.py` / `test_cip004c_gpy_models.py` / `test_ess.py` updated.
- **SVI Bayesian GPLVM**: `PySviBayesGplvm` in `wrap_gplvm.cpp/h`; `CSviBayesGplvm.cpp` moved to `GPC_LIBGP_CXX_SOURCES`; `gpc.SviBayesianGPLVM` / `gpc.models.SviBayesianGPLVM` exposed. Smoke tests in `test_cip005C_wave2.py` pass.
- **CIP-005A accepted**: status updated; backlog `2026-12-12_cip005A-multiclass-ess.md` created as Ready.
- **Public-name audit backlog**: `2026-12-12_cip005C-gpy-public-name-audit.md` created as Ready.
- **Docs**: `docs/gpy-116-capability-matrix.md` and `docs/python-facade.md` updated.

### 2026-12-23 (Compression)
Distilled into formal docs: [docs/gpy-116-capability-matrix.md](../docs/gpy-116-capability-matrix.md) and [docs/python-facade.md](../docs/python-facade.md). Marked `compressed: true`.
