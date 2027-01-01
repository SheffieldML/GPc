# CIP-0015 tutorial checklist → `gpc` (CIP-001D Phase D)

Native demos/CLI remain the primary share format ([CIP-0015](../../cip/cip0015.md)). This table maps the same GPy checklist items to the Python façade where it exists. Gap policy and non-goals: [docs/python-facade.md](../../docs/python-facade.md#gaps-vs-gpy-010). Living capability bar: [docs/gpy-116-capability-matrix.md](../../docs/gpy-116-capability-matrix.md) ([CIP-005C](../../cip/cip005C.md) / [REQ-0024](../../requirements/req0024_gpy-116-full-equivalence.md)).

Last refresh: **2026-12-13** (post Waves 1–2 / CIP-005A / CIP-0055 Closed).

## In the Python subset (notebooks / recipes / constructors)

| GPy tutorial / example | Native GPc | `gpc` Python |
|---|---|---|
| `basic_gp` / `toy_rbf_1d` | [regression_1d](../../docs/tutorials/regression_1d.md) | `gpc.models.GPRegression(X, Y, kernel=k)` with `gpc.kern.*` — [side-by-side](./gpy_side_by_side.md); notebook [`examples/toy_1d_regression.ipynb`](../examples/toy_1d_regression.ipynb) teaches `predict` / `predict_noiseless` (CIP-0031) |
| `sparse_GP_regression_1D` | [sparse_regression_1d](../../docs/tutorials/sparse_regression_1d.md) (DTCVAR) | Notebook [`examples/sparse_gp_regression_1d.ipynb`](../examples/sparse_gp_regression_1d.ipynb); `SparseGPRegression` / `approx="dtcvar"` / `"fitc"` / `"dtc"`. Prefer `SparseGPRegression` for collapsed sparse; `gpc.models.SVGP` is Hensman uncollapsed (`CSvgp`) — passing `approx=` raises `FutureWarning` and delegates to the old collapsed path (CIP-005C Wave 2) |
| Olympics-style 1-D | CLI / pods data via scripts | Notebooks: `examples/olympic_marathon.ipynb`, `examples/mlp_olympic.ipynb` (need `pods`); `plot_1d(..., noiseless=)` |
| `basic_kernels` / custom compounds | CIP-000C catalogue + paths | Notebook [`examples/basic_kernels_compound.ipynb`](../examples/basic_kernels_compound.ipynb); CIP-0038 / CIP-004A catalogue + `+` / `*` / `active_dims` + CIP-0027 Bias vs signal-only; `k.K` / thin `k.plot` |
| GPy `ExpQuad` naming | [param-paths](../../docs/param-paths.md) | Notebook [`examples/expquad_regression.ipynb`](../examples/expquad_regression.ipynb); script twin `examples/expquad_regression.py` |
| MLP / arcsin vs RBF | CIP-000C / CIP-001D Phase F | [`examples/mlp_olympic.ipynb`](../examples/mlp_olympic.ipynb) (year-scale `weight_variance` init in notebook; GPy defaults stay `1`) |
| Weight-space inducing | [CIP-0028](../../cip/cip0028.md) | [`examples/weightspace_ridge_1d.ipynb`](../examples/weightspace_ridge_1d.ipynb) |
| `basic_classification` (EP) | [cgp_ep_classification](../../docs/tutorials/cgp_ep_classification.md); IVM large-\(N\) — [ivm_unitsquare](../../docs/tutorials/ivm_unitsquare.md) | [`examples/basic_classification.ipynb`](../examples/basic_classification.ipynb); `gpc.GPClassification` EP/Laplace (CIP-0036) with `ep_eta` / `ep_delta` / `laplace_*` knobs. Sparse EP: `SparseGPClassification(..., inference="ep")` or `approx="epdtc"` ([CIP-005D](../../cip/cip005D.md); [`examples/sparse_ep_classification.py`](../examples/sparse_ep_classification.py)). IVM: `gpc.IVM` ([CIP-005E](../../cip/cip005E.md); [`examples/ivm_unitsquare.py`](../examples/ivm_unitsquare.py)) |
| Coregionalization / ICM | [coregionalization_toy](../../docs/tutorials/coregionalization_toy.md) | `gpc.kern.Coregionalize` / `IndexWhite`, `gpc.util.multioutput`, `GPCoregionalizedRegression` (CIP-0038 Phase D). Sparse MixedNoise object-graph teaching still thin |
| GPLVM / Bayesian GPLVM / MRD | [gplvm_oil100](../../docs/tutorials/gplvm_oil100.md), [bgplvm_oil100](../../docs/tutorials/bgplvm_oil100.md), [mrd](../../docs/tutorials/mrd.md) | `gpc.models.GPLVM`, `BayesianGPLVM`, `MRD` (CIP-0039). SVI / minibatch: `gpc.SviBayesianGPLVM` — [`examples/svi_bayesian_gplvm.ipynb`](../examples/svi_bayesian_gplvm.ipynb) (CIP-005C Wave 2 / CIP-0030) |
| SVGP (uncollapsed) | [svgp](../../docs/tutorials/svgp.md) | `gpc.models.SVGP` / `CSvgp` — [`examples/hensman_svgp.ipynb`](../examples/hensman_svgp.ipynb) ([CIP-002A](../../cip/cip002A.md) / CIP-005C Wave 2); not GPy `core.SVGP` API identity |
| Deep GP (DSVI) | [deepgp](../../docs/tutorials/deepgp.md) | `gpc.models.DeepGP` ([CIP-0035](../../cip/cip0035.md)) |
| Likelihood zoo / links | [likelihood_zoo](../../docs/tutorials/likelihood_zoo.md) | `gpc.likelihoods` + Laplace / GH VE where supported ([CIP-003A](../../cip/cip003A.md) / [CIP-004E](../../cip/cip004E.md)); EP cavity for Poisson/Student-t ([CIP-0059](../../cip/cip0059.md)) |
| Warped / TP / state-space | native tests | `WarpedGP`, `InputWarpedGP`, `TPRegression` ([CIP-0052](../../cip/cip0052.md)); `StateSpace` + `gpc.kern.sde_*` ([CIP-004B](../../cip/cip004B.md)) |
| Hyperparameter / latent MCMC | [optimisers](../../docs/optimisers.md), [ess_probit](../../docs/tutorials/ess_probit.md), [whitened_joint_hmc](../../docs/tutorials/whitened_joint_hmc.md) | `gpc.inference.hmc`, `elliptical_slice` (elementwise + multi-class `(S,N,C)` — [CIP-005A](../../cip/cip005A.md)), `whitened_joint_hmc`, `inla` ([CIP-003B](../../cip/cip003B.md) / [CIP-0053](../../cip/cip0053.md) / [CIP-0057](../../cip/cip0057.md) / [CIP-0044](../../cip/cip0044.md)) |
| `models_basic` constrain / `fix` | CIP-0014 paths | `constrain_*` / `fix` / `unfix` / `is_fixed` / path `tie`; `gpc.core.ParameterTree` ([CIP-005F](../../cip/cip005F.md) Closed) |

Install: see [`../README.md`](../README.md). Windows wheels: hard-gated via [CIP-0055](../../cip/cip0055.md) (Closed).

## Public tutorial notebooks

Teaching / Colab ports of this checklist live in the SheffieldML notebook repo:

- [SheffieldML/notebook `GPc/`](https://github.com/SheffieldML/notebook/tree/main/GPc) ([CIP-0007](https://github.com/SheffieldML/notebook/blob/main/cip/cip0007.md))
- Package-local smoke notebooks and scripts remain under [`../examples/`](../examples/)

## Still deferred or thin (use native tutorials / backlog)

These are **open gaps or teaching holes**, not missing class names.

| Topic | Status | Owner |
|---|---|---|
| Sparse EP / EPDTC classification | Done — notebook + script | [CIP-005D](../../cip/cip005D.md); [`sparse_ep_classification.ipynb`](../examples/sparse_ep_classification.ipynb) |
| IVM as a `gpc` classifier | Done — notebook + script | [CIP-005E](../../cip/cip005E.md); [`ivm_unitsquare.ipynb`](../examples/ivm_unitsquare.ipynb) |
| Support vector machine (not in GPy) | Done — tutorial | [CIP-0071](../../cip/cip0071.md); [svm](../../docs/tutorials/svm.md) |
| SVI Bayesian GPLVM façade | Done — notebook + script | [`svi_bayesian_gplvm.ipynb`](../examples/svi_bayesian_gplvm.ipynb) |
| Hensman uncollapsed SVGP | Done — notebook + script | [`hensman_svgp.ipynb`](../examples/hensman_svgp.ipynb) |
| Multi-class / block ESS | Done — `elliptical_slice` → `(S,N,C)` | [CIP-005A](../../cip/cip005A.md) Closed |
| EP `eta`/`delta` and Laplace knobs | Done on `GPClassification` | CIP-005C Wave 2 |
| Windows binary wheels | Done — hard-gated `windows-2022` + delvewheel | [CIP-0055](../../cip/cip0055.md) Closed |
| Sparse `likelihood.variance` teaching | Done | Lead with `likelihood.variance` in sparse README / bindings; pytest round-trip vs `beta` ([`2026-11-21_cip0027-python-sparse-likelihood-variance`](../../backlog/features/2026-11-21_cip0027-python-sparse-likelihood-variance.md)) |
| `ParameterTree` / post-paramz API | Done — `gpc.core.ParameterTree` snapshot façade | [CIP-005F](../../cip/cip005F.md) Closed |
| Full GPy/`paramz` object graph, regex indexing | Non-goal (use paths / ParameterTree) | [REQ-0024](../../requirements/req0024_gpy-116-full-equivalence.md) |

**Share-format reminder:** Jupyter is an optional ease-of-use surface. GPy notebooks remain the **spec/checklist**; CIP-0015 native CLI + gnuplot remain the primary verified share format ([docs/tutorials/README.md](../../docs/tutorials/README.md)).
