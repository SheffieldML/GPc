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
| `CGp::pkern` | Borrowed / shared with caller | No | Same pointer often shared across copies; LSan may report if caller never frees |
| `CGp::pnoise` | Borrowed / shared | No | Same |
| `CGp::pX`, `CGp::py` | Borrowed data | No | Caller owns matrices |
| `CGplvm::pkern`, `dynKern` | Borrowed | No | Comments: “want to destroy … not sure how” |
| `CGplvm::pX`, `bK` | Mixed | Partial | `pX` often `new`’d in load paths |
| `CGplvm::gX` | Owned scratch | Needs check | `vector<CMatrix*>` allocated in init |
| `CIvm::pkern`, `pnoise` | Borrowed | No | Same convention as GP |
| `CIvm::M`, `L`, `Linv` | Owned arrays | Needs check | `new CMatrix[numCovStruct]` |
| `CPpa::C` | Owned | Needs check | `vector<CMatrix*>` |
| `CPpa::M`, `L`, `Linv` | Owned arrays | Needs check | Same pattern as IVM |
| `CSvgp::pkern` / inducing / mean | Mixed | Partial | Some `delete` in dtor / setters |

## Intentional process-lifetime

| Site | Rationale |
|------|-----------|
| `python/src/module.cpp` `py::exception` singleton | Destroying after interpreter finalisation aborts (CIP-003B) |

## Phase-1 policy

- Fail CI on **definite** leaks attributable to GPc / tests.
- Do not fail on “still reachable” from OpenBLAS / libgfortran without evidence.
- Prefer fixing destroy paths over suppressions when LSan points at owned `CMatrix*` arrays.
