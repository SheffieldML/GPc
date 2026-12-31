# CIP-0064 ownership inventory (Phase 0)

Snapshot of remaining raw-pointer ownership after [CIP-0008](../cip0008.md) (`CMatrix` Rule of Five) and [CIP-000A](../cip000A.md) (compound/tensor `unique_ptr`). This is an audit aid for sanitizer findings — not a rewrite plan.

## Already owned (RAII / smart pointers)

| Site | Mechanism |
|------|-----------|
| `CMatrix::vals` | Destructor / move / deep copy (CIP-0008) |
| `CComponentKern::components` | `vector<unique_ptr<CKern>>` (CIP-000A) |
| `CTransformable` transforms | `~CTransformable` calls `clearTransforms()` (CIP-0064); compounds / `CConvKern` `unlinkTransforms()` first |
| `CGp::pmean` | `shared_ptr<CMean>` (CIP-0042) |
| `CGp::pInducing` | Raw but **owned**; `~CGp` / setters `delete` |

## Model-level raw pointers (deferred from CIP-000A)

| Site | Role (convention) | Destructor frees? | Notes |
|------|-------------------|-------------------|-------|
| `CGp::pkern` | Borrowed at construct; stream / MATLAB load sets `ownKernel` | Yes when `ownKernel` | Constructors still borrow; `readParamsFromStream` takes ownership |
| `CGp::pnoise` | Borrowed at construct; stream / MATLAB load sets `ownNoise` | Yes when `ownNoise` | Same |
| `CGp::betaTransform` | Owned when non-null | Yes | Always `delete` in `~CGp` |
| `CGp::pX`, `CGp::py` | Borrowed data | No | Caller owns matrices |
| `CGplvm::pkern`, `dynKern` | Borrowed | No | Comments: “want to destroy … not sure how” |
| `CGplvm::pX`, `bK` | Mixed | Partial | `pX` often `new`’d in load paths |
| `CGplvm::gX` | Owned scratch | Yes (2026-12-30) | `vector<CMatrix*>` allocated in init; copying is disabled |
| `CIvm::pkern`, `pnoise` | Borrowed | No | Same convention as GP |
| `CIvm::M`, `L`, `Linv` | Owned arrays | Yes (2026-12-30) | `vector<CMatrix>` |
| `CBayesGplvm` and `CMrd` transforms | Owned | Yes (2026-12-30) | `unique_ptr` |
| `CPpa::C` | Owned | Needs check | `vector<CMatrix*>` |
| `CPpa::M`, `L`, `Linv` | Owned arrays | Needs check | Same pattern as IVM |
| `CSvgp::pkern` / inducing / mean | Mixed | Partial | Some `delete` in dtor / setters |

## Intentional process-lifetime

| Site | Rationale |
|------|-----------|
| `python/src/module.cpp` `py::exception` singleton | Destroying after interpreter finalisation aborts (CIP-003B) |

## Gate policy (Phase 2)

- Hard-fail ASan/LSan CI on **definite** leaks attributable to GPc / tests (Tiers A/B).
- Do not fail on “still reachable” from OpenBLAS / libgfortran without evidence.
- Prefer fixing destroy paths over suppressions when LSan points at owned allocations.
- Memcheck nightly uses the same definite-only rule; job stays soft.
