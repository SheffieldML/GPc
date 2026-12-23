---
author: "Neil Lawrence"
created: "2026-12-08"
id: "005B"
last_updated: "2026-12-23"
status: "Closed"
compressed: true
related_requirements: ["0016", "0013", "0007", "0002", "0008"]
related_cips: ["002D", "003F", "0009", "0014", "0050", "004D", "0025"]
tags:
- cip
- performance
- gpu
- kernels
- cmatrix
- parameters
- pytree
title: "Backend-neutral numerical core: bulk kernels, CMatrix primitives and contiguous parameters before any GPU route"
---

# CIP-005B: Backend-neutral numerical core before any GPU route

> CIPs describe HOW to achieve requirements (WHAT). This CIP delivers the prerequisites that every route in [REQ-0016](../requirements/req0016_gpu-training-decision.md) shares, without choosing one. It completes item B2 of [CIP-002D](./cip002D.md) Part B ("the bulk interfaces should be the only hot-path API"), which was recorded but never scheduled, and it is the storage half of a later parameter-tree CIP.

> **Scheduling:** Closed 2026-12-13 after green Elemcount E1 pairs on `main` (#241). Universal non-virtual `getParam`/`setParam` remains deferred. [CIP-005F](./cip005F.md) is Accepted (ParameterTree façade).

## Status

- [x] Proposed - Initial idea documented (post-`0.1.0` implementation)
- [x] Accepted - Approved, ready to start work (2026-12-13)
- [x] In Progress - Actively being implemented (2026-12-13)
- [x] Implemented - Work complete, awaiting verification (Phases 0–5)
- [x] Closed - Verified and complete (green E1 on `main`, #241, 2026-12-13)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

GPc's hot paths read and write matrix elements one at a time from outside `CMatrix`. On the CPU that is cheap: `getVal`/`setVal` are inline and compile to an index in release builds. It is what blocks a GPU route. With device-resident matrices, each such access is a host↔device transfer, and the measured counts are hundreds of thousands to millions per optimiser step, growing with \(N\), \(M\) and the minibatch size (Evidence). Four structures cause this:

1. the `CKern` contract is element-wise (`computeElement`, `getGradParam(i)`, per-point `getGradX`); whole-matrix methods are optional and default to element loops;
2. sparse, variational and likelihood glue (LQ stacking, triangle copies, \(q(\mathbf u)\) packing, per-datum marginals) is written as loops instead of `CMatrix` operations;
3. parameters are single numbers behind `setParam(double, i)` switches, with no contiguous buffer to upload or pack;
4. kernels keep `mutable` workspaces, so where data lives is decided inside kernels.

This CIP fixes all four. It does not choose a backend and adds no device code. The rule it establishes: **outside `CMatrix`, code on a per-evaluation path does no element access that grows with data size.** Element access inside `CMatrix` is the backend's business. The rule is measured by a checked-in callgrind harness.

**Which requirements?** Prerequisites for [REQ-0016](../requirements/req0016_gpu-training-decision.md) (all options), intra-evaluation work in [REQ-0013](../requirements/req0013_intra-eval-kernel-parallelism.md), CPU speed under [REQ-0007](../requirements/req0007_competitive-default-build.md), verification under [REQ-0002](../requirements/req0002_runnable-verification.md), and parameter access under [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md).

## Motivation

### No GPU door is closed

[REQ-0016](../requirements/req0016_gpu-training-decision.md) asks for a choice among a native backend (A), GPc as CPU reference with GPU training elsewhere (B), and drop-in GPU BLAS (C). [docs/target-architecture.md](../docs/target-architecture.md) currently reads as if B were settled. It is not: A remains open. A and B share one precondition: hot paths expressed as whole-array operations on explicit, contiguous state. Under A that is what a device backend implements. Under B it is the decomposition a JAX or PyTorch port copies, and the shape of the shared fixtures. C gains little either way (CIP-002D B1). Doing this work first keeps A and B open and costs nothing if C is chosen.

### Evidence

All tooling and raw output are in [`cip/cip005B/evidence/`](./cip005B/evidence/) ([results](./cip005B/evidence/results.md)). Reproduce with `cip/cip005B/evidence/build_O0.sh` then `run_cases.sh` from the repo root.

**Method.** `benchGPc` is built at `-O0 -g` so nothing is inlined, and callgrind records every call to `CMatrix::getVal`/`setVal`/`addVal` with its caller. Each case runs with `--reps 1` and `--reps 3`; the difference divided by two is the exact count for one timed step (setter plus objective and gradient), with setup removed. Callers in `CMatrix.{h,cpp}` (`sumRow`, `dotMultiply`, `logDet`) are excluded from the metric. These are call counts, not time: on the CPU they are cheap, and on a device each one would be a transfer.

**E1. Per-step element access from outside `CMatrix`.**

| Case | Sizes measured | Per-step accesses | Growth | Main callers |
|---|---|---|---|---|
| Dense, RBF + white | \(N\)=200, 400 | 833; 1,633 | \(\approx 4N\) | `fillSymWorkspace` diagonal, `CWhiteKern::compute` |
| Dense, MLP + white | \(N\)=200, 400 | 241k; 963k | \(\approx 6.0N^2\) | `CMlpKern::getGradParams` (4\(N^2\)), `CMlpKern::compute` (2\(N^2\)) |
| DTCVAR (LQ), RBF | \((N,M)\)=(1000,50), (2000,50), (1000,100) | 318k; 578k; 736k | \(\approx 5.2NM + 21M^2\) | `lqFormQ`, `lqBuildStackedIA`, `CGp::updateAD`, `gpCovGrads` |
| DTCVAR (LQ), MLP | same | 1.05M; 2.02M; 2.23M | \(\approx 19.4NM + 29M^2\) | `CMlpKern::getGradParams`, `mlpFirstArgGrad`, `CMlpKern::compute`, LQ glue |
| FITC (LQ), RBF | (1000,50), (2000,50) | 345k; 630k | \(\approx 5.7NM\) | as DTCVAR, plus `gpCovGrads` |
| SVGP full batch, RBF | as DTCVAR | 315k; 597k; 661k | \(\approx 5.6NM + 8.5M^2\) | `CSvgp::elboGrad`, `expectedLogLikBatch`, `fillMarginals`, triangle helpers |
| Deep GP, RBF (L=2, H=5, D=10) | \((B,M)\)=(64,20), (128,20), (64,40) | 202k; 309k; 528k | \(\approx\)1,700 per batch point at \(M\)=20; large \(M^2\) term | `marginalsGradAt`, `packQGradsFromMS`, `upperCholOfS`, `objectiveGradBatch`, `packOptIntoStochastic` |
| Deep GP, MLP (same) | same | 263k; 427k; 664k | \(\approx\)2,600 per batch point at \(M\)=20 | as RBF, plus MLP kernel gradients |

Reading: the stationary dense path is already clean (CIP-002D, CIP-0025). The rest falls into four groups:
- **Element-wise kernel maths:** the MLP family in every model.
- **Sparse glue:** for example, `lqBuildStackedIA` builds \([I\mid A]\) by `setVal` though `CMatrix::setMatrix` exists.
- **Variational-parameter packing:** \(q(\mathbf u)\) Cholesky factors are packed into the flat vector element by element, \(O(M^2)\) per output per step.
- **Per-datum marginal and likelihood loops.**

**E2. Static view.** There are 4,365 element-access call sites in `C*.cpp` outside `CMatrix.cpp`, about 3,670 of them in numerical routines (heuristic by function name). 1,999 are in `CKern.cpp`, led by `getGradParams` (575) and `getGradX` (221).

**E3. The kernel contract.**
- **Required by `CKern`:** `computeElement`, `diagComputeElement`, `getGradParam(index, …)`, per-point `getGradX(g, X, pointNo, X2)`, `getDiagGradX` and `setParam(double, i)`.
- **Optional:** the whole-matrix methods, whose defaults loop over the per-element ones.

Coverage of the whole-matrix methods across the 72 `CKern` subclasses (resolving inheritance):

| Method | Classes declaring it |
|---|---|
| \(K(X,X_2)\) | 51 / 72 |
| \(\partial\theta\) given \(\partial L/\partial K\) | 57 / 72 |
| \(\operatorname{diag}K\) | 16 / 72 |
| `vector<CMatrix*>` bulk \(\partial X\) | 0 / 72 |
| \(\partial X\) from a cotangent (CIP-003F `inducingGradX` form) | 9 / 72 |
| \(\partial Z\) from a cotangent | 8 / 72 |

Declaring a whole-matrix method does not make it whole-matrix inside. Of the bodies in `CKern.cpp`, 24 of 33 `compute` and 37 of 50 `getGradParams` still loop element-wise. `CMlpKern` is one of them, as E1 shows.

**E4. Parameter storage.**
- `CRbfKern::setParam` switches on the index to assign `inverseWidth` or `variance`. `CTransformable`, `CDist` and `CNoise` work the same way.
- `CTransform::atox`, `xtoa` and `gradfact` take one `double`.
- `getTransParams` and `getGradTransParams` search `transArray.transIndex` with `find`, per parameter.
- No component owns a contiguous parameter buffer, so nothing can be uploaded once per step, and the variational parameters have to be packed element by element (E1, deep GP rows).
- GPy 1.20's `ParameterTree` (GPy CIP-0017) stores each leaf as a flat array with shape, transforms, fixed mask and priors. GPc has no equivalent leaf.

### What is not the problem

`getVal`/`setVal` themselves. In `RELEASE=1` builds `BOUNDCHECK` is `((void)0)` and the accessors are a single indexed load or store. The `_NDLPYTHON` checked branch is never enabled by any build file. Rewriting call sites for CPU speed alone would gain little except where a loop replaces BLAS-shaped work: the MLP kernel, where [backlog: MLP bulk grads](../backlog/infrastructure/2026-11-22_mlp-kern-bulk-grads.md) already measures 1.1–2× against JAX.

## Detailed Description

### Rule

On any path executed once per objective or gradient evaluation, code outside `CMatrix` does no element access whose count depends on \(N\), \(M\), the minibatch size \(B\) or the number of layer outputs. It calls `CMatrix` operations (BLAS/LAPACK wrappers and the primitives in Part 1) instead. Element access stays legal for setup, I/O, display, tests and per-parameter scalars. Tests check the rule with the E1 harness (Testing Strategy).

### Part 1 — `CMatrix` primitive vocabulary

`CMatrix` already covers much of what the hot loops do: `setMatrix`/`getMatrix` block copies, `copySymmetric`, `scaleRow`/`scaleCol`, `dotMultiply`/`dotDivide`, `exp`/`log`/`tanh`/`sigmoid`, row and column reductions, `appendCols`/`appendRows`. Phase 1 audits each E1 caller against this list and adds only the missing operations, each with a CPU reference implementation and a unit test. Expected additions:
- triangle pack and unpack ("vech"), and lower↔upper and symmetrise copies (`upperToLower`, `lowerToSymmetric`, `phiTrilHalfDiag` today);
- row gather and scatter by index list (minibatch blocks; target-architecture rule 3);
- named element-wise maps not yet present (`asin`, `sqrt`, `erf`, `erfcx`, `log1p`, `expm1`, clamp), and fused multiply-add forms where a kernel needs them.

**No arbitrary element callbacks.** A `std::function` per element cannot run on a device. Kernel-specific point maps keep the array form already used by `CStationaryKern::mapR2ToK(double* out, const double* in, n)`: one call per array. A backend supplies its own version per kernel family.

### Part 2 — Whole-matrix kernel contract (CIP-002D B2)

The methods every kernel must implement become:

| Method | Meaning |
|---|---|
| `compute(K, X, X2)`, `compute(K, X)`, `diagCompute(d, X)` | values |
| `getGradParams(g, X, X2, G)`, `getGradParams(g, X, G)`, `getDiagGradParams(g, X, gdiag)` | \(\partial L/\partial\theta\) given \(G=\partial L/\partial K\) |
| `gradXFromCotangent(gX, X, X2, G)` | \(g_X(n,:) \mathrel{+}= \sum_m G(n,m)\,\partial k(x_n, x^{(2)}_m)/\partial x_n\) (generalises CIP-003F `inducingGradX`/`inducingGradZ`) |
| `gradXDiagFromCotangent(gX, X, gdiag)` | diagonal input gradient |

Changes from today:
- `computeElement`, `diagComputeElement`, `getGradParam(i)` and per-point `getGradX` stop being required. They move to an opt-in adapter base, `CElementwiseKern`, which supplies the whole-matrix methods by looping over them, as the defaults do today. Existing and out-of-tree kernels keep working on the CPU by deriving from the adapter.
- `bool isBulkNative() const` is true for kernels whose whole-matrix methods are written as matrix operations. A future device backend refuses non-native kernels loudly instead of running them element by element.
- The `vector<CMatrix*>` form of `getGradX`, with one \(N_2\times d\) matrix per data point, is deprecated. No kernel overrides it, and its output is not a contiguous array.
- Compound and tensor kernels (`CCmpndKern`, `CTensorKern`) are native if all their children are.

Porting order follows E1 and use:
1. MLP family (`CMlpKern`, `CMlpardKern`; the ReLU kernels delegate to shared helpers and are checked, not assumed, in Phase 2);
2. ARD stationary (`CRbfardKern`, `CMatern32ardKern`, `CMatern52ardKern`, `CRatQuadardKern`), `CLinardKern`, `CPolyKern`/`CPolyardKern`, `CCoregionalizeKern`, `CStdPeriodicKern`;
3. the remainder.

The tail may stay on the adapter indefinitely. That is a recorded state, not a failure.

### Part 3 — Sparse, variational and likelihood glue on primitives

Each E1 caller outside the kernels is rewritten on Part 1 primitives or BLAS:
- **LQ path:** `lqBuildStackedIA` (block copy), `lqFormQ`, `lqFactorWide`;
- **sparse gradients:** `CGp::updateAD`, `gpCovGrads`, `cholSymbolicRevLower`;
- **`CSvgp`:** `elboGrad`, `marginalsGradAt`, `fillMarginals`/`fillMarginalsFromX`, `expectedLogLikBatch`, `accumulateDataTermQGrads`, `upperCholOfS`, `klGradPackedQ`;
- **`CDeepGp`:** `objectiveGradBatch`.

`CNoise`'s batched methods already take contiguous blocks. Their `const double*` arguments become `CMatrix` (or column-view) arguments, so that ownership of where the data lives stays with `CMatrix` (CIP-002D B1).

### Part 4 — Contiguous parameter storage

Each `CTransformable` (kernels, noise models, mean functions, inducing families, variational families) owns one contiguous parameter block, plus a short list of **leaf descriptors**: `{name, shape, offset, transforms, fixed mask, priors}`. The descriptor fields deliberately match GPy 1.20's `ParameterTree.Leaf`, so a later parameter-tree CIP can expose GPc's state in the same shape without another storage change. Naming of the tree and its flatten order belong to that later CIP. Concretely:
- `getParam(i)` / `setParam(v, i)` become non-virtual reads and writes of the block, followed by a single virtual `onParamsChanged()` hook. It replaces today's per-class switch plus `invalidateWorkspace()` and keeps the CIP-0009 cache protocol.
- `CTransform` gains array forms (`atox`, `xtoa`, `gradfact` over a range). Transforms are stored per leaf, so `getTransParams` stops searching `transIndex` for each parameter.
- `getOptParams` / `setOptParams` become block copies through the CIP-0050 tie and fix projection (gather/scatter, done once per call).
- Variational parameters become leaves: the \(q(\mathbf u)\) mean (\(M\times D\)) and the per-output lower Cholesky factor stored packed. `packQGradsFromMS`, `packOptIntoStochastic` and similar per-step packing loops become block copies or Part 1 triangle primitives.
- Path names (CIP-0014), ties (CIP-0050), priors and bounds (CIP-004D), stream formats and the Python façade are unchanged. Paths resolve to `(leaf, flat index)`.

### Part 5 — Workspaces owned outside kernels

Kernels keep parameters only (target-architecture rule 2).
- Kernel scratch such as `CStationaryKern::m_workKRect` and the symmetric workspace moves to an explicit workspace object owned by the model and passed into whole-matrix calls, following CIP-002D QW7.
- Model-side caches in `CGp` and `CSvgp` stay under the CIP-0009 protocol. They are declared as workspaces so a backend can later decide where they live.
- Concurrency semantics under [REQ-0010](../requirements/req0010_documented-concurrency-contract.md) are unchanged: one model per thread.

### Out of scope

- Choosing a REQ-0016 option, device code, CUDA/HIP toolchains or GPU CI.
- Mixed precision (CIP-002D B4); everything stays FP64.
- The parameter tree's naming, nesting and flatten order, and JAX registration (a follow-on CIP, aligned with GPy CIP-0017).
- Element access in setup, I/O, display and tests.

### Proposed amendments outside this CIP

These are changes to other governance documents, proposed here and made separately:
- [REQ-0016](../requirements/req0016_gpu-training-decision.md): add an acceptance criterion that the decision record must not preclude option A, and that the backend-neutral prerequisites (this CIP) are met before an option is accepted.
- [docs/target-architecture.md](../docs/target-architecture.md): replace "Under CIP-002D Part B that is option B" with wording that B is one route and GPc keeps A open. Rules 2, 3 and 5 gain a pointer to this CIP's rule.

## Implementation Plan

Each phase is a separate PR, keeps all suites green under `CHECKS=full` and `RELEASE=1`, and records E1 before and after in the PR.

1. **Phase 0: harness.** Check in `cip/cip005B/evidence/` (done with this proposal), add a `make elemcount` convenience target, and record the baseline (this document).
2. **Phase 1: primitives and sparse glue (Parts 1 and 3, `CGp` side).**
   - Primitive audit and additions.
   - Rewrite the LQ, `updateAD`, `gpCovGrads` and triangle helpers.
   - Gate: the DTCVAR and FITC RBF rows of E1 lose their \(NM\) term (outside-`CMatrix` counts identical at \(N\)=1000 and 2000).
3. **Phase 2: whole-matrix kernel contract (Part 2).**
   - Interface change, `CElementwiseKern` adapter and `isBulkNative()`.
   - Port the MLP family.
   - Gates:
     - the dense and DTCVAR MLP rows lose their \(N^2\) and \(NM\) terms;
     - `testKern` compares every ported kernel against its element-wise oracle;
     - `checkGradients` passes.
   - Then port ARD and the other priority kernels.
4. **Phase 3: parameter blocks (Part 4).**
   - Leaf descriptors, array transforms, block `get/setOptParams`, variational leaves.
   - Gates:
     - deep GP rows lose their \(M^2\)-per-output packing terms;
     - `testParamPaths`, CIP-0050 tie tests and CIP-004D prior tests pass;
     - `.model` round-trips are byte-identical.
5. **Phase 4: `CSvgp`/`CDeepGp` per-datum loops and workspaces (Parts 3 and 5).**
   - Gate: SVGP and deep GP rows lose their \(N\), \(NM\) and per-batch-point terms.
6. **Phase 5: enforcement and docs.**
   - E1 harness as a warn-only CI job on paths touching numerics (CIP-002E tiering), then a hard gate on the "does not grow with size" check.
   - Update the `lapack-owns-linear-algebra` tenet examples.
   - Land the amendments above.

## Backward Compatibility

- **C++ API.**
  - Kernels outside this repo that implement only the element-wise methods must derive from `CElementwiseKern` (a one-line change). The adapter gives the same CPU results.
  - `getGradX(vector<CMatrix*>&, …)` is deprecated for one release, then removed.
  - `CTransform` gains methods without removing any.
- **Numerics.** Values change only by reassociation round-off. They must agree with the element-wise oracles to `MATCHTOL`, and existing fixtures pass at their tolerances (as CIP-002D).
- **Unchanged:** parameter paths, ties, priors, the `.model` and interchange formats, the CLI and the Python façade.
- **CPU speed.** Phases must not regress `bench-timing` medians beyond noise. MLP paths are expected to get faster.

## Testing Strategy

- **Equivalence:** each rewritten routine is compared with the code it replaces (kept as the oracle) in `testKern`, `testLQAdjoint`, `testCholAdjoint`, `testCGp`, `testSvgp`, `testDeepGp`, including \(M=N\) and near-duplicate inputs.
- **Gradients:** `checkGradients` on every ported kernel and model path.
- **Element-access scaling:** the E1 harness at two sizes per case. The phase gates require the outside-`CMatrix` count to be identical across sizes for the paths that phase covers. Finally all E1 cases must pass, plus an ARD kernel case and a likelihood-zoo case to be added to `cases.txt`.
- **Parameters:** path, tie, fix, prior and stream round-trip tests; a new test checks that leaf descriptors cover every optimiser coordinate exactly once.
- **Performance:** `bench-timing` workflow, before and after each phase.

## Open Questions (resolved 2026-12-13)

1. **Parameter block storage:** one contiguous `CMatrix` (row or column vector) owned by each `CTransformable`, plus a separate leaf-descriptor list `{name, shape, offset, transforms, fixed mask, priors}`. Keeps residency in `CMatrix` (CIP-002D B1); descriptors match GPy `ParameterTree.Leaf` for CIP-005F.
2. **O(N) diagonal host loops:** move in Phase 1 (`CWhiteKern::compute`, stationary diagonal fill). The CIP rule requires this; tolerate only until that PR merges.
3. **`CNoise` batched APIs:** take `CMatrix` (or documented column-view) arguments, not raw `const double*`. Host-until-backend promises are insufficient for the residency rule.
4. **Kernel long tail:** `CElementwiseKern` adapter is acceptable indefinitely. `isBulkNative() == false` is a recorded state; a future device backend refuses those kernels.

## Related Requirements

- [REQ-0016](../requirements/req0016_gpu-training-decision.md): GPU training route (prerequisites for all options; amendment proposed above).
- [REQ-0013](../requirements/req0013_intra-eval-kernel-parallelism.md): intra-evaluation BLAS/OpenMP.
- [REQ-0007](../requirements/req0007_competitive-default-build.md): competitive default build (MLP speed).
- [REQ-0002](../requirements/req0002_runnable-verification.md): verification of rewritten paths.
- [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md): parameter access (paths unchanged on new storage).

## Implementation Status

- [x] Phase 0: evidence harness and baseline (`cip/cip005B/evidence/`); `make elemcount` (2026-12-13)
- [x] Phase 1: `CMatrix` primitives and `CGp` sparse glue (E1 Linux reconfirm via `elemcount` workflow)
- [x] Phase 2: `CElementwiseKern` / `isBulkNative()`; MLP (+ ARD) bulk `getGradParams` (priority-kernel tail remains)
- [x] Phase 3: contiguous parameter blocks, array transforms, variational leaves (vech pack; SVGP/DeepGP packing rewrite; RBF/MLP/Bias/Cmpnd leaves; deep-GP cases in `cases-ci.txt`). Universal non-virtual `getParam`/`setParam` deferred.
- [x] Phase 4: `CSvgp`/`CDeepGp` per-datum loops; `CStationaryWork` owned by the model (TLS fallback)
- [x] Phase 5: `elemcount` CI hard-fails size-growth pairs (`gate_pairs.py`); REQ-0016 / target-architecture / tenet amendments. Green on `main` (#241).

### Progress

#### 2026-12-13

Accepted after GPyc `0.1.0` release. Open questions locked. Phase backlog spawned. Landed Phase 0–2 code paths; Phase 3 leaf/`CParamLeaf` + `paramBlock` helpers and array transforms; Phase 4 `marginalsGradAt` scaleCol; Phase 5 warn-only workflow + docs. CIP-005F remains Proposed until Phase 3 leaf migration completes. Hard Close waits on E1 gates for Phases 3–4.

#### 2026-12-13 (Phase 3)

`packLowerTri`/`unpackLowerTri` + column↔row segment; `packQGradsFromMS` / stochastic get-set / `klGradPackedQ` / `packOptIntoStochastic` on primitives; priority kernels on `paramBlock`+leaves; fixed `syncParamBlockFromParams` to load via `getParam`. CIP-005F Accepted (Part 4 storage ready).

#### 2026-12-13 (Phase 4)

`columnDotPairs`, `gatherRowsFrom`/`gatherColsFrom`, `scaleColsFrom`/`scaleRowsFrom`, `copyStridedFromCol0`, `clampLatentDiag`, row-segment copy/axpy. `fillMarginals`/`fillMarginalsFromX` use column dots; `upperCholOfS` uses `transposeLowerToUpper`; `marginalsGradAt` is ger+column-scale+gemv; Gaussian `expectedLogLikBatch` is closed-form; `CDeepGp::objectiveGradBatch` gather/reparam/axpy. `CHECKS=full` `testSvgp`/`testDeepGp` green.

#### 2026-12-13 (Phase 4 workspace)

`CStationaryWork` holds r²/K scratch. `CStationaryKern` stores only an epoch and an optional bind pointer; default is `thread_local`. `CGp`/`CSvgp`/`CGplvm` bind model-owned work. GEMM distance fill uses `rowNormsSquared`/`addOuterSum` (no `X.getVal` nest).

#### 2026-12-13 (Phase 5 hard E1)

`gate_pairs.py` compares outside-`CMatrix` counts on [`pairs-ci.txt`](./cip005B/evidence/pairs-ci.txt). `elemcount.yml` is a hard job (no `continue-on-error`). Green on `main` via #241 (DTCVAR/FITC/SVGP \(N\) pairs; DeepGP \(M\) pair). Closed (`compressed: false`). Universal non-virtual `getParam`/`setParam` remains deferred.

## References

- [CIP-002D](./cip002D.md): Part A quick wins; Part B items B1 (residency), B2 (kernel evaluation model), B5 (granularity).
- [CIP-003F](./cip003F.md): cotangent-form input and inducing gradients; GEMM data term.
- [CIP-0009](./cip0009.md): cache protocol (the hook for workspaces and residency).
- [CIP-0014](./cip0014.md), [CIP-0050](./cip0050.md), [CIP-004D](./cip004D.md): paths, ties, priors on top of the new storage.
- [CIP-0025](./cip0025.md): BLAS-owned distances (the model for stationary kernels).
- [docs/target-architecture.md](../docs/target-architecture.md): rules 2, 3, 5.
- GPy CIP-0017 and `GPy/core/parameterization/parameter_tree.py` (SheffieldML/GPy `main`, 1.20 line): leaf schema that Part 4 matches.
- [Evidence results](./cip005B/evidence/results.md).

### 2026-12-23 (Compression)
Distilled into formal docs: [docs/build-and-ci.md](../docs/build-and-ci.md) (Elemcount workflow and element-access rule) and [docs/target-architecture.md](../docs/target-architecture.md). Marked `compressed: true`.
