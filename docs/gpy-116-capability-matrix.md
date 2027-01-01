# GPy 1.16.0 capability matrix (`gpc`)

Single source for [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md) / [CIP-005C](../cip/cip005C.md).  
Pin: **GPy 1.16.0**. Status legend: `ok` | `thin` | `missing` | `nongoal`.  
**Audit (2026-12-12):** public-name pass over `gpc.models` / `__all__` vs this matrix — `Present` ≡ `ok`/`thin`, `Missing` ≡ `missing`, `Out-of-scope` ≡ `nongoal`. Release gate: [CIP-0060](../cip/cip0060.md) / `python/scripts/check_capability_matrix.py`.

The gaps table in [python-facade.md](./python-facade.md) is a short view of `missing`/`thin` rows here.

Last audit refresh: **2026-12-13** (CIP-005F Closed: `gpc.core.ParameterTree` ok; `paramz` remains nongoal).

## Models / inference

| GPy 1.16 surface | C++ | `gpc` | Parity test | Notebook | Status | Track |
|---|---|---|---|---|---|---|
| `GPRegression` | `CGp` FTC | `models.GPRegression` | python tests | `toy_1d_regression` | ok | CIP-001D |
| `SparseGPRegression` / VarDTC | `CGp` DTCVAR | `SparseGPRegression` | python tests | `sparse_gp_regression_1d` | ok | CIP-0026/27 |
| Collapsed sparse alias `SVGP` | — | Prefer `SparseGPRegression`; old `SVGP(approx=…)` → FutureWarning | `test_cip005C_wave2` | `sparse_gp_regression_1d` | ok | CIP-005C Wave 2 |
| Hensman `core.SVGP` | `CSvgp` | `models.SVGP` / `models.CSvgp` | `testSvgp` / `test_cip005C_wave2` | `hensman_svgp` | ok | CIP-005C Wave 2 |
| `GPClassification` EP/Laplace FTC | `CGp` EP/Laplace | `GPClassification` | CIP-0036 | `basic_classification` | ok | CIP-0033/36 |
| EP `eta`/`delta` knobs | `CEpInference` | `GPClassification.ep_eta/ep_delta` | `test_gp_classification` | — | ok | CIP-005C Wave 2 |
| Laplace `tol`/`jitter`/`max_iters` | `CLaplaceInference` | `GPClassification.laplace_*` | `test_gp_classification` | — | ok | CIP-005C Wave 2 |
| Sparse EP / EPDTC classification | `CGp` EPDTC | `SparseGPClassification(..., inference="ep")` | CIP-005D | `sparse_ep_classification` | ok | CIP-005D |
| IVM classifier | `CIvm` | `models.IVM` / `gpc.IVM` | CIP-005E | `ivm_unitsquare` | ok | CIP-005E |
| Support vector machine (not in GPy) | `CSvm` | `models.SVM` / `gpc.SVM` | `testSvm` / `test_cip0071_svm` | [svm](./tutorials/svm.md) | ok | CIP-0071 |
| `GPLVM` / `BayesianGPLVM` / `MRD` | `CGplvm` / `CBayesGplvm` / `CMrd` | matching façades | CIP-0039 | thin | ok | CIP-0039 |
| SVI Bayesian GPLVM | `CSviBayesGplvm` | `models.SviBayesianGPLVM` | `test_cip005C_wave2` | `svi_bayesian_gplvm` | ok | CIP-005C Wave 2 / CIP-0030 |
| `BayesianGPLVMMiniBatch` | CIP-0051 | façade | CIP-0051 | thin | ok | CIP-0051 |
| `SparseGPClassificationUncertainInput` | CIP-0051 | façade | CIP-0051 | thin | ok | CIP-0051 |
| `PEP` sparse | `CGp` PEP | approx=`pep` | CIP-0051 | thin | ok | CIP-0051 |
| `DeepGP` | `CDeepGp` | `models.DeepGP` | CIP-0035 | thin | ok | CIP-0035 |
| `WarpedGP` / `InputWarpedGP` / `TPRegression` | CIP-0052 | façades | CIP-0052 | thin | ok | CIP-0052 |
| `StateSpace` + `sde_*` | CIP-004B | façades | CIP-004B | thin | ok | CIP-004B |
| `GPCoregionalizedRegression` / ICM | CIP-0038 | façades | CIP-0038 | thin | ok | CIP-0038 |
| `GPHeteroscedasticRegression` | CIP-0051 | façade | CIP-0051 | thin | ok | Present |
| HMC hypers | `CHmc` | `inference.hmc` | CIP-003B | thin | ok | CIP-003B |
| ESS latents (elementwise) | `CEss` | `elliptical_slice` | CIP-0053 | `ess_probit` | ok | CIP-0053 |
| ESS multi-class | `CEss` \(I_K\otimes K\) | `elliptical_slice` `(S,N,C)` | CIP-005A | softmax smoke | ok | CIP-005A |
| Control-variable MH latents | `CControlVar` | `control_variables` | CIP-0062 | `control_variables_regression` | ok | CIP-0062 (\(D=1\)) |
| Whitened joint HMC | CIP-0057 | façade | CIP-0057 | tutorial | ok | CIP-0057 |
| INLA hypers | CIP-0044 | `inference.inla` | CIP-0044 | thin | ok | CIP-0044 |
| EP/Laplace knobs (`eta`/`delta`) | `CEpInference` | `GPClassification.ep_eta/delta` | `test_gp_classification` | — | ok | CIP-005C Wave 2 |

## Kernels / likelihoods / means / params

| GPy 1.16 surface | C++ | `gpc` | Status | Track |
|---|---|---|---|---|
| `GPy.kern` catalogue (1.16rc + sde) | `CKern` | `gpc.kern` | ok | CIP-0038/4A/4B/48 |
| `GPy.likelihoods` + links | `CNoise` / `CLink` | `gpc.likelihoods` | ok | CIP-003A/4E |
| `MixedNoise` | `CMixedNoise` | façade | ok | CIP-004F |
| Mean functions | `CMean` | `gpc.mappings` | ok | CIP-0042 |
| Path get/set / constrain / priors / tie | CIP-0014/4D/50 | façades | ok | CIP-0014+ |
| `paramz` attribute graph / regex index | — | — | nongoal | REQ-0024 |
| `ParameterTree` / pytree API | CIP-005F A–C | `gpc.core.ParameterTree` | ok | CIP-005F Closed; optional JAX; not paramz |

## Packaging / teaching

| Surface | Status | Track |
|---|---|---|
| Linux/macOS wheels | ok | CIP-002C |
| Windows wheels | ok (CIP-0055 Closed; hard-gated) | CIP-0055 |
| Tutorial ↔ façade checklist | ok | `python/docs/subset_checklist.md` |
| Release idioms / matrix CI | ok | CIP-0060 |
| Emukit / BO downstream | ok (optional; `gpc.emukit.GPcModelWrapper`, smokes skip without Emukit) | CIP-0061 / REQ-0026 |

## Update rule

When closing a child CIP under CIP-005C, update the matching row(s) here and the short gaps table in [python-facade.md](./python-facade.md).
