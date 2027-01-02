# Python façade (`gpc`)

Maintainer decisions for the NumPy-facing wrapper. Install and API recipes live in [`python/README.md`](../python/README.md); this page records why the surface looks the way it does.

**Design**: [CIP-001D](../cip/cip001D.md) · [CIP-002F](../cip/cip002F.md) · [CIP-0020](../cip/cip0020.md) · [CIP-002C](../cip/cip002C.md) · [CIP-0055](../cip/cip0055.md) · [CIP-0033](../cip/cip0033.md) · [CIP-0034](../cip/cip0034.md) · [CIP-0036](../cip/cip0036.md) · [CIP-0038](../cip/cip0038.md) · [CIP-003A](../cip/cip003A.md) · [CIP-002A](../cip/cip002A.md) · [CIP-004B](../cip/cip004B.md) · [CIP-004C](../cip/cip004C.md)–[CIP-0052](../cip/cip0052.md) · [CIP-005D](../cip/cip005D.md) · [CIP-005E](../cip/cip005E.md) · [CIP-0053](../cip/cip0053.md) · [CIP-005A](../cip/cip005A.md) · [CIP-0057](../cip/cip0057.md) · [CIP-0060](../cip/cip0060.md) · [CIP-0062](../cip/cip0062.md)  
**Requirements**: [REQ-000E](../requirements/req000E_gpy-facing-python-facade.md) · [REQ-0017](../requirements/req0017_python-facade-help-docstrings.md) · [REQ-0019](../requirements/req0019_nonconjugate-inference-ep-laplace.md) · [REQ-001B](../requirements/req001B_gpy-aligned-likelihood-zoo.md) · [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md) · [REQ-0025](../requirements/req0025_release-validation-suite.md)  
**Compression**: [compression-checklist-000A-0052.md](./compression-checklist-000A-0052.md)

## Role

`gpc` is an ease-of-use boundary for GPy users: NumPy in/out, familiar constructors (`GPRegression`, `gpc.kern.*`), path get/set, `optimize` / `predict`. SCG, kernels, and sparse algebra stay in C++. It is **not** a paramz clone and does not claim GPy API identity. Native CLI/demos remain the primary share format for tutorial parity ([CIP-0015](../cip/cip0015.md)); file interchange is [CIP-0016](../cip/cip0016.md) (**Closed** on the GPc adapter — `gpc.interchange` / `CInterchange` / `gp import|export`; GPy `to_wire` and peer-toolbox adapters live in `gp-scuderia`).

## Concurrency ([CIP-001F](../cip/cip001F.md) / [REQ-0010](../requirements/req0010_documented-concurrency-contract.md))

One wrapped model is **not free-threaded**. Do not share a live model across threads. The GIL stays held for the duration of `optimize` (and other C++ entry points) unless a later CIP proves release is safe under the C++ contract. Independent model instances with separate kernels are fine on different threads once BLAS nesting is pinned (`OPENBLAS_NUM_THREADS=1` / `gpc.set_num_threads(1)`). Full contract: [numerics.md](./numerics.md).

## Locked decisions ([CIP-001D](../cip/cip001D.md))

1. **pybind11** extension `_gpc` plus thin pure-Python `gpc` package.
2. **Import name `gpc`**; PyPI / TestPyPI distribution name is **`GPyc`** (`gpc` was unavailable on PyPI; [CIP-002C](../cip/cip002C.md) anticipated a distinct dist name).
3. **Ergonomics ≈ GPy recipes**, not Parameterized/`__setattr__` magic. Paths use the CIP-0014 grammar; optional `m['rbf.lengthscale']` sugar delegates to it.
4. **NumPy at the boundary only.** No Python callbacks inside objective, gradient, kernel compute, or sparse factorisation. Outer-iteration observers ([CIP-001E](../cip/cip001E.md)) are allowed; opt-out is free.
5. **Same modelling subset as native tutorials** first (FTC, sparse DTCVAR, MLP/arccos, GPy-form `kern` / compound `+`). Loud errors on shape/path mistakes.
6. **Build:** day-to-day editable via `python/Makefile` against root `libgp`; **Linux/macOS/Windows wheels** via scikit-build-core + thin CMake ([CIP-0020](../cip/cip0020.md) / [CIP-002C](../cip/cip002C.md) / [CIP-0055](../cip/cip0055.md) Closed). Make remains the blessed native/CI path. PyPI production publish is maintainer sign-off after TestPyPI smoke.

Deferred from 001D close: richer CIP-001E optimiser/model display landed with [CIP-001E](../cip/cip001E.md). Living checklist: [`python/docs/subset_checklist.md`](../python/docs/subset_checklist.md).

## Gaps vs GPy (`0.1.0`)

`gpc` aims at **GPy recipes**, not API identity ([REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)). Against GPy `v1.16.0`-shaped surfaces, **GPyc 0.1.0** covers the modelling bar below. Parameter access is **path get/set** (CIP-0014 / ties / `m['…']` sugar) plus a thin post-`paramz` [`ParameterTree`](./param-paths.md#parametertree-cip-005f) snapshot ([CIP-005F](../cip/cip005F.md)).

| Gap | GPy expectation | `gpc` in 0.1.0 | Track |
|---|---|---|---|
| Sparse EP / EPDTC | Sparse Bernoulli EP classifiers | `SparseGPClassification` + `GPClassification(approx="epdtc")` | [CIP-005D](../cip/cip005D.md) ✅ |
| IVM classifier | Active-set large-\(N\) path in GPc native | `gpc.models.IVM` via `CIvm` | [CIP-005E](../cip/cip005E.md) ✅ |
| Uncollapsed SVGP API | `GPy.core.SVGP` / paramz graph | `gpc.models.SVGP` wraps `CSvgp` (Hensman); FutureWarning on old `approx` usage | CIP-005C Wave 2 ✅ |
| SVI Bayesian GPLVM | Minibatch BGPLVM in Python | `gpc.SviBayesianGPLVM` via `CSviBayesGplvm` | CIP-005C Wave 2 ✅ |
| EP/Laplace knobs | `eta` / `delta` / iteration controls on the model | `GPClassification.ep_eta/delta`, `laplace_tol/jitter/max_iters` | CIP-005C Wave 2 ✅ |
| Multi-class latent ESS | Block softmax / robust-max slice | `elliptical_slice` → `(S,N,C)` | [CIP-005A](../cip/cip005A.md) ✅ |
| Control-variable MH latents | Independent fixed-\(\theta\) MCMC column | `control_variables` (\(D=1\)) | [CIP-0062](../cip/cip0062.md) ✅ |
| Windows `pip install` | Wheel on Win | Hard-gated `windows-2022` wheels + delvewheel | [CIP-0055](../cip/cip0055.md) ✅ |
| `paramz` attribute graph / regex index | `Parameterized` / `IndexOperations` | Non-goal (use paths) | [REQ-0024](../requirements/req0024_gpy-116-full-equivalence.md) |
| `ParameterTree` / pytree | GPy post-paramz leaf API | `gpc.core.ParameterTree` (optional JAX) | [CIP-005F](../cip/cip005F.md) Closed |

Porting map: [`python/docs/gpy_side_by_side.md`](../python/docs/gpy_side_by_side.md). Tutorial ↔ façade checklist: [`python/docs/subset_checklist.md`](../python/docs/subset_checklist.md).

## Models and naming

- **Collapsed sparse:** `SparseGPRegression` (DTCVAR). The name `SVGP` now wraps `CSvgp` (Hensman uncollapsed); passing `approx=...` to `SVGP` raises a `FutureWarning` and delegates to the old collapsed path for backward compatibility (CIP-005C Wave 2).
- **Uncollapsed SVGP:** `gpc.models.CSvgp` and the renamed alias `gpc.models.SVGP` — string kernel, `beta`, Adam + `natgrad_gamma`. Not GPy `core.SVGP` API identity ([tutorials/svgp.md](./tutorials/svgp.md)).
- **SVI Bayesian GPLVM:** `gpc.SviBayesianGPLVM` / `gpc.models.SviBayesianGPLVM` — wraps `CSviBayesGplvm`; constructor `(Y, input_dim, num_inducing, beta, kernel, name)`; `optimize(iters, batch_size, adam_lr)`, `elbo()`, `latent_mean()`, `latent_variance()`, `inducing_inputs()` (CIP-005C Wave 2 / CIP-0030).
- **Deep GP:** `gpc.models.DeepGP` ([CIP-0035](../cip/cip0035.md) / [CIP-0041](../cip/cip0041.md)); see [deepgp.md](./deepgp.md).
- **Aliases / restarts:** CIP-004C (`optimize_restarts`); warped / TP: CIP-0052; mixed noise: CIP-004F.
- **Priors / bounds / ties:** CIP-004D (`constrain_bounded`, expanded `gpc.priors`); CIP-0050 path-based `tie` / `untie` / `ties` at the `COptimisable` boundary (not `paramz` `tie_to`).
- **Kern catalogue:** CIP-0038 + CIP-004A (GPy 1.16rc remainder); ReLU CIP-0043; SIM/LFM CIP-0048; mean functions [mean-functions.md](./mean-functions.md).
- **State-space / SDE ([CIP-004B](../cip/cip004B.md)):** `gpc.kern.sde_*` Markov forms (`sde_Exponential`, `sde_Matern32`, `sde_Matern52`, …), `Kern.sde()` where defined, and `gpc.models.StateSpace` for \(O(N)\) Kalman/RTS inference. Exact Markov kernels match dense `CGp` to `MATCHTOL`; composed / Padé forms (`sde_RBF`, `sde_StdPeriodic`) are approximate; `sde_RatQuad` refuses like GPy. Parity: `testSdeKern` / `testStateSpace` / `testSdePhase3` and `python/tests/test_cip004B_phase4_statespace.py`.

## Classification ([CIP-0033](../cip/cip0033.md) / [CIP-0034](../cip/cip0034.md) / [CIP-0036](../cip/cip0036.md))

- **`gpc.GPClassification(X, Y, kernel=..., inference="ep"|"laplace")`** — dense FTC Bernoulli–probit; EP is the default GPy path; Laplace optional with full latent predict (CIP-0036).
- Predictive: `predict` / `predict_noiseless` → latent \(f_*\); `predict_proba` / `predictive_probabilities` → \(P(y=1)\).
- **Sparse EP / EPDTC ([CIP-005D](../cip/cip005D.md)):** `SparseGPClassification` and `GPClassification(approx="epdtc")` on `CGp`; example `python/examples/sparse_ep_classification.py`.
- **IVM ([CIP-005E](../cip/cip005E.md)):** `gpc.IVM` / `gpc.models.IVM` over native `CIvm`; example `python/examples/ivm_unitsquare.py`. Choosing `select_crit`: [ivm_selection](./tutorials/ivm_selection.md).
- **Support vector machine ([CIP-0071](../cip/cip0071.md)):** `gpc.SVM` over `CSvm`, a non-probabilistic baseline that takes any `gpc.kern` kernel. No `predict_proba` and no `optimize`; see the [tutorial](./tutorials/svm.md).
- Teaching: [`python/examples/basic_classification.ipynb`](../python/examples/basic_classification.ipynb); capability matrix in [gpy-116-capability-matrix.md](./gpy-116-capability-matrix.md) (GPy 1.20 delta: [gpy-120-capability-matrix.md](./gpy-120-capability-matrix.md)) / [gpy_side_by_side](../python/docs/gpy_side_by_side.md).
- C++: `CGp::setEpInference` / `setLaplaceInference` / `laplaceLatentMeanVar`; tutorial [cgp_ep_classification](./tutorials/cgp_ep_classification.md). Large-\(N\) active-set remains IVM ([ivm_unitsquare](./tutorials/ivm_unitsquare.md)).
- Likelihood site caches are not façade-visible; ADF state lives in inference workspaces ([CIP-0034](../cip/cip0034.md)).

## Release validation ([CIP-0060](../cip/cip0060.md) / [REQ-0025](../requirements/req0025_release-validation-suite.md))

`python/release_validation/` holds short construct → train → predict/sample idioms keyed to the capability matrix, plus persistence smokes. Run with `pytest python/release_validation -m release`. Matrix drift: `python python/scripts/check_capability_matrix.py`. Soft CI: `.github/workflows/release-validation.yml`; wheel `test-command` can include the release marker.

**Emukit BO surrogate** ([CIP-0061](../cip/cip0061.md) / [REQ-0026](../requirements/req0026_emukit-downstream-harness.md)): `gpc.emukit.GPcModelWrapper` is a thin duck-typed Emukit `IModel` over `GPRegression` / `SparseGPRegression`. Install `GPyc[emukit]` for the optional loop smokes under `python/release_validation/emukit_smokes/` (`pytest -m emukit`); without Emukit they skip via `importorskip`. Adapter unit tests in `python/tests/test_cip0061_emukit_adapter.py` never require Emukit. The smoke directory is deliberately not named `emukit/` so it cannot shadow the installed Emukit package on `PYTHONPATH`.

## Likelihood zoo ([CIP-003A](../cip/cip003A.md) / [CIP-003E](../cip/cip003E.md) / [CIP-004E](../cip/cip004E.md))

- Scalar families in `gpc.likelihoods` / `CNoise` (Student-t, Poisson, Binomial, Exponential, Gamma, skews, …) with Laplace on dense `GPRegression` and GH VE on SVGP / DeepGP where supported.
- Multi-class: robust-max and softmax for SVGP / DeepGP ([CIP-003E](../cip/cip003E.md)); CVI natgrad unsupported for robust-max.
- Links / remaining GPy likelihood surfaces: CIP-004E. Tutorial: [tutorials/likelihood_zoo.md](./tutorials/likelihood_zoo.md).

## Help and docstrings ([CIP-002F](../cip/cip002F.md))

Interactive discoverability is a **separate** requirement from the porting narrative:

- Source of truth for REPL/IDE help is `__doc__` on the public surface (`help(gpc.GPRegression)`, IPython `?`).
- Markdown side-by-side guides stay the GPy porting story ([`python/docs/`](../python/docs/)).
- Cover the documented REQ-000E subset; expand when new façade surfaces land.
- Sphinx autodoc may consume the same strings later; it is not a close blocker.
- Smoke: `python/tests/test_help_docstrings.py`.

## Where to read next

| Need | Location |
|---|---|
| Install (wheel / editable / Colab TestPyPI) | [`python/README.md`](../python/README.md) |
| GPy porting map | [`python/docs/gpy_side_by_side.md`](../python/docs/gpy_side_by_side.md) |
| Gaps vs GPy (living) | [Gaps vs GPy (`0.1.0`)](#gaps-vs-gpy-010) · [`python/docs/subset_checklist.md`](../python/docs/subset_checklist.md) |
| Subset checklist | [`python/docs/subset_checklist.md`](../python/docs/subset_checklist.md) |
| Classification tutorial | [tutorials/cgp_ep_classification.md](./tutorials/cgp_ep_classification.md) |
| Architecture (likelihood / sites) | [target-architecture.md](./target-architecture.md) |
| CMake / wheels / OpenBLAS threading | [build-and-ci.md](./build-and-ci.md) |
