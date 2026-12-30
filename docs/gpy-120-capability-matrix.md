# GPy 1.20.0 capability matrix (`gpc`)

Single source for [REQ-0029](../requirements/req0029_gpy-120-equivalence.md) / [CIP-0066](../cip/cip0066.md).  
Pin: **GPy 1.20.0** (tracking `main` until `v1.20.0rc1`, 2027-01-25). Status legend: `ok` | `thin` | `missing` | `nongoal` | `deferred (1.20.x)`.  
Inherits: [gpy-116-capability-matrix.md](./gpy-116-capability-matrix.md). This file lists only surfaces that 1.20 adds or changes; every other row is as in the 1.16 matrix. Release gate: `python/scripts/check_capability_matrix.py` (checks both pins).

Rows for GPy work not merged by rc1 move to `deferred (1.20.x)` under GPy's freeze rule (GPy CIP-001F), not `missing`.

Last audit refresh: **2026-12-23** (Phase 0 of CIP-0066).

## Changed or added in 1.20

| GPy 1.20 surface | C++ | `gpc` | Parity test | Notebook | Status | Track |
|---|---|---|---|---|---|---|
| Sparse `sparse_linalg="lq"` default (VarDTC, FITC, sparse EP) | `CGp` `SparseLinalgLQ` (opt-in) | default `stable`; `sparse_linalg="lq"` opt-in | `bench/cip0066_lq` | — | missing | CIP-0066 Phase 3 |
| `AperiodicMatern32` / `AperiodicMatern52` | `CAperiodicMatern32Kern` / `CAperiodicMatern52Kern` | `kern.AperiodicMatern32` / `kern.AperiodicMatern52` | `test_cip004a_phase2_gpy_parity.py` (skips on GPy < 1.20) | — | ok | CIP-0066 Phase 2 |
| `LFM1` deprecated → `EQ_ODE1` | `CSimKern` | `kern.EQ_ODE1` (= `Sim`); `LFM1` never exposed | — | — | ok | CIP-0066 |
| `paramz` module-path deprecation warnings | — | — | — | — | nongoal | CIP-005F (`paramz` nongoal) |
| MCMC `require_priors=True` default | `CHmc` | `inference.hmc` raises `GpcError` on improper target | 1.20 no-prior parity test | — | thin | CIP-0066 Phase 3 |
| Gradients by parameter name (`m.gradient`) | `CGp::naturalGradients` | `parameter_gradients()` | `test_cip0069_natural_gradients.py` | — | ok | CIP-0069; dense and sparse regression |
| `RatQuad`, `MLP`, `Poly` covariances | `CRatQuadKern`, `CMlpKern`, `CPolyKern` | same arguments, same covariance | `test_cip0070_kernel_conventions.py` | — | ok | CIP-0070 |
| `ParameterTree` leaf schema | — | `gpc.core.ParameterTree` | `test_cip0069_parameter_tree.py` (kernel leaf names and values; skips on GPy < 1.20) | — | ok | CIP-005F / CIP-0069 |
| Kernel input / diagonal gradients (GPy CIP-0018) | `CKern` analytic | — | parity rows only if GPy ships | — | thin | GPy CIP-0018 (Proposed) |
| Block Laplace / softmax (GPy CIP-0019) | CIP-003E / CIP-005A | softmax / block likelihoods | parity rows only if GPy ships | — | thin | GPy CIP-0019 (Proposed) |
| State-space modernisation (GPy CIP-001A) | CIP-004B | `StateSpace` + `sde_*` | parity rows only if GPy ships | — | thin | GPy CIP-001A (Proposed) |

The `thin` rows for GPy CIP-0018 / 0019 / 001A have working `gpc` surfaces but no 1.20 parity test yet; they become `ok` when GPy merges and a parity row lands, or `deferred (1.20.x)` if GPy defers them at rc1.
