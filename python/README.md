# `gpc` — Python façade for GPc (CIP-001D)

Thin NumPy-facing wrapper around the C++ GPc core. Optimisation and kernels stay in C++; this package is an ease-of-use boundary for GPy users ([REQ-000E](../requirements/req000E_gpy-facing-python-facade.md)). Maintainer design notes: [docs/python-facade.md](../docs/python-facade.md) ([CIP-001D](../cip/cip001D.md) / [CIP-002F](../cip/cip002F.md)).

## Install / build

### Users — pip wheel (CIP-002C)

**Distribution name:** `GPyc` on PyPI / TestPyPI; **import** remains `import gpc`. No CMake / gfortran / system OpenBLAS required for a published wheel.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install GPyc                 # PyPI → import gpc
export OPENBLAS_NUM_THREADS=1
python -c "import gpc; print(gpc.__file__); print(gpc.__version__)"
# optional clean-venv checklist (from a repo checkout):
#   python python/scripts/smoke_installed_gpc.py
```

**Colab / notebooks:** example notebooks under `python/examples/` use `%pip install --quiet --upgrade GPyc` (real PyPI). Optional extras: `GPyc[plot]`, `GPyc[examples]`.

**TestPyPI (pre-release dry-runs only):**

- `pip install --no-cache-dir --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "GPyc==…"`.
- Keep `--extra-index-url https://pypi.org/simple/` so NumPy resolves from real PyPI.
- Use `--no-cache-dir` after a new TestPyPI upload: pip can keep a stale simple index.
- Lineage: `0.1.0a1`–`0.1.0a14` (2026-11-19 …) grew the façade from RBF/ExpQuad through MLP, sparse DTCVAR, classification, GPLVM/MRD/DeepGP, likelihood zoo, state-space, HMC/ESS, and related parity work.
- **`0.1.0` (2026-12-13):** first numbered release. Sparse EP / EPDTC + IVM façades ([CIP-005D](../cip/cip005D.md) / [CIP-005E](../cip/cip005E.md)); Hensman `SVGP` rename + SVI Bayesian GPLVM + EP/Laplace knobs + multi-class ESS ([CIP-005C](../cip/cip005C.md) Waves 1–2 / [CIP-005A](../cip/cip005A.md)); Windows hard-gated wheels ([CIP-0055](../cip/cip0055.md)); release-validation idioms + capability-matrix CI ([CIP-0060](../cip/cip0060.md)); default `sparse_linalg=stable` ([CIP-0056](../cip/cip0056.md)); teaching notebooks for Wave 1–2 surfaces. Parameter access in 0.1.0 is **path get/set** (CIP-0014 / ties); post-`paramz` `ParameterTree` is deferred ([CIP-005F](../cip/cip005F.md)). See [docs/python-facade.md](../docs/python-facade.md#gaps-vs-gpy-010).
- **`0.1.1` (2026-12-23):** additive release after 0.1.0 (rc1 on TestPyPI 2026-12-22). Nonlinear transcription-regulation ODE likelihoods: `gpc.models.TranscriptionRegulation` and `gpc.inference.transcription_mcmc` ([CIP-0063](../cip/cip0063.md) / [REQ-0027](../requirements/req0027_nonlinear-latent-force-ode-likelihoods.md)); control-variable MCMC for GP latents, `gpc.inference.control_variables` ([CIP-0062](../cip/cip0062.md)); post-`paramz` `gpc.core.ParameterTree` ([CIP-005F](../cip/cip005F.md)); `gpc.emukit` surrogate wrapper ([CIP-0061](../cip/cip0061.md)); collapsed deep GP-LVM `gpc.DeepGPLVM` ([CIP-0065](../cip/cip0065.md)); `SparseGPRegression` documents `likelihood.variance` ahead of `beta` ([CIP-0027](../cip/cip0027.md)); EP sequential rank-1 site updates. Native CLI: `--sparse-linalg` has no short form, so `-L` is unambiguously `--Learn-scales`.
- **`0.1.2` (2026-12-29):** precision fix, with small additions. **Fix:** matrix transposes were rounded to single precision (`DTRANSR`), which gave SVGP and DTCVAR gradients a relative error of up to about 5e-4 with 128 or fewer inducing points; results that depend on these gradients will move by about this much. All earlier releases are affected, so upgrading is recommended. **Behaviour change:** `gpc.models.TranscriptionRegulation` now puts its default `gamma:1,1` prior on the sensitivity of every non-reference gene, so multi-gene models have a proper posterior ([CIP-0063](../cip/cip0063.md)). **Added:** `gpc.kern.AperiodicMatern32` / `AperiodicMatern52` ([CIP-0066](../cip/cip0066.md)); opt-in `natgrad_linalg="lq"` for `SVGP` / `CSvgp`, more accurate at very low noise, and `--natgrad-linalg` for the native `svgp` CLI ([CIP-001B](../cip/cip001B.md)). Native `.model` files keep a non-default `sparse_linalg` ([CIP-0056](../cip/cip0056.md)). Defaults for `sparse_linalg` (`stable`) and `natgrad_linalg` (`gram`) are unchanged.
- **Unreleased:** `parameter_gradients()`, `log_likelihood_gradient()`, `opt_param_names()` and `checkgrad()` ([CIP-0069](../cip/cip0069.md); see [Gradients](#gradients-cip-0069)). **Changed:** `StateSpace.log_likelihood_gradient()` returns shape `(P,)`, not `(1, P)`. **Fixed:** `SparseGPRegression.raw_opt_params()` and `set_raw_opt_params()` with tied parameters, which ran past the end of the vector. **Changed:** `parameter_tree()` leaves hold the value their name states, so `rbf.lengthscale` is now the lengthscale, not its inverse square; a lone RBF's leaf is named `lengthscale`, not `inverseWidth`; and `MLP` leaves are `weight_variance` and `bias_variance`. `unflatten()` changes in the same way, and `flatten()` does not for kernels that already had leaves. **Added:** leaves for noise, inducing inputs and mean function; fixes and ties made on the model; `parameter_tree()` on `SparseGPRegression`, `CSvgp` and `SVGP`. **Fixed:** trees of kernels such as `Matern32` and `Linear` were empty, `sde_RatQuad` could not be used in a model; and `SVGP` raises for a kernel object, a non-Gaussian likelihood and other unsupported arguments, which it silently ignored in 0.1.0 to 0.1.2. **Fixed:** sparse models with a prior on a kernel parameter trained with a wrong gradient, because the prior was counted twice (or left out, for weight-space and Hermite inducing). Refit models that used one. An `Exponential` inside a kernel such as `Symmetric` or `IndependentOutputs` now reports its lengthscale correctly by name. **Fixed:** `MRD`, `DeepGPLVM` and `DeepGP` with ARD kernels (the default for the first two) trained with a wrong gradient, because each input scale was transformed twice. Refit models that used them: results will change, and `MRD` usually reaches a better bound. **Changed kernels** ([CIP-0070](../cip/cip0070.md)): `RatQuad`, `MLP` and `Poly` now give GPy's covariance for the same arguments, so models that use them will differ from 0.1.2. To reproduce an old model, use `RatQuad(lengthscale=l * sqrt(power))`, `MLP(variance=v * pi / 2)`, or `Poly(scale=weight_variance, bias=bias_variance, order=degree)`; the old default degree was 2. Model files from earlier versions load unchanged, but 0.1.2 cannot read new files that contain a `RatQuad`.

macOS wheels from CI currently require a recent macOS (deployment target follows Homebrew bottle `minOS` on `macos-15`). Linux wheels are manylinux. Windows wheels are self-contained (`delvewheel` vendors OpenBLAS + Fortran runtime under `gpyc.libs`); no MSVC/`ifx`/system OpenBLAS needed for a published wheel.

### Contributors — editable / source (toolchain required)

### Makefile path (day-to-day, CIP-001D)

From the repository root (with `make.inc` configured — copy `make.osx` or `make.linux`):

```bash
python3 -m venv python/.venv
source python/.venv/bin/activate
pip install pybind11 numpy pytest
cd python && make && make test
```

### scikit-build / editable install (CIP-0020 Phase B)

Builds `_gpc` via the repo-root thin CMake (OpenBLAS + Fortran). Make remains the blessed native/CI path; this is the packaging-oriented path.

```bash
python3 -m venv python/.venv
source python/.venv/bin/activate
# Homebrew macOS: point CMake at OpenBLAS (and prefer g++/gfortran like make.osx).
export CMAKE_PREFIX_PATH="$(brew --prefix openblas)"
export CXX="$(/bin/ls "$(brew --prefix gcc)/bin"/g++-[0-9]* | sort -V | tail -1)"
export FC="$(/bin/ls "$(brew --prefix gcc)/bin"/gfortran-[0-9]* | sort -V | tail -1)"
pip install -e "python/[test]"
pytest -q python/tests
```

`python/Makefile` stays supported for editable development without scikit-build.

### Binary wheels (CIP-002C / CIP-0055)

GitHub Actions workflow [`.github/workflows/wheels.yml`](../.github/workflows/wheels.yml) builds manylinux, macOS, and Windows wheels with **cibuildwheel** (path-triggered; failures fail the check). Config lives in this `pyproject.toml` under `[tool.cibuildwheel]`.

- **Linux:** `auditwheel` vendors OpenBLAS + libgfortran into the wheel.
- **macOS:** `delocate` vendors the same; `MACOSX_DEPLOYMENT_TARGET` is aligned to Homebrew bottle `minOS` on the runner (currently `macos-15` → typically 15.x). Wheels are self-contained (no Homebrew at import). Lowering the macOS floor further needs rebuilding OpenBLAS/gfortran from source, not stock brew bottles.
- **Windows ([CIP-0055](../cip/cip0055.md) Closed):** `windows-2022` MSVC + Intel `ifx` + vcpkg OpenBLAS/LAPACK/pybind11; `delvewheel` vendors DLLs into `gpyc.libs`. Clean venv: `pip install GPyc` → `import gpc` with no local maths toolchain.
- **CI checks:** `python/scripts/check_native_deps.py` plus `pytest` on the repaired wheel (all three platforms).

**Threading / concurrency:** one `gpc` model is **not free-threaded** — do not call `optimize` / `predict` on the same instance from multiple threads. The GIL stays held across `optimize`. Independent models with separate kernels may run on different threads; `ndlutil` RNG is per-thread ([CIP-001F](../cip/cip001F.md) / [REQ-0010](../requirements/req0010_documented-concurrency-contract.md)). For wheel installs set `OPENBLAS_NUM_THREADS=1` or `gpc.set_num_threads(1)` (and avoid nesting with OpenMP; see [docs/build-and-ci.md](../docs/build-and-ci.md) / [docs/numerics.md](../docs/numerics.md)) unless you have measured otherwise. CI wheel tests set this already.

### Publishing (maintainers)

Workflow [`.github/workflows/publish-wheels.yml`](../.github/workflows/publish-wheels.yml):

| Trigger | Behaviour |
| --- | --- |
| `workflow_dispatch` → **artifacts-only** | Build + upload `gpc-wheels` artifact (no PyPI) |
| `workflow_dispatch` → **testpypi** | Build + OIDC publish to TestPyPI (`environment: testpypi`) |
| `workflow_dispatch` → **pypi** or GitHub **Release** | Build + OIDC publish to PyPI (`environment: pypi`); Release also attaches `.whl` assets |

**One-time Trusted Publisher setup** (preferred over API tokens):

1. Create GitHub Environments `testpypi` and `pypi` (optional reviewers / wait timer on `pypi`).
2. On [TestPyPI](https://test.pypi.org/) / [PyPI](https://pypi.org/): Publishing → Trusted Publishers → add pending publisher for `SheffieldML/GPc`, workflow `publish-wheels.yml`, environment `testpypi` or `pypi`.
3. First successful publish creates the `GPyc` project (or attaches to the pending publisher you registered); re-run if the pending publisher was added after a failed attempt.

Dry-run without PyPI: Actions → **Publish wheels** → `artifacts-only`, then download `gpc-wheels` and `pip install` a `.whl` into a clean venv + `smoke_installed_gpc.py`.

Optional extras (not required for `import gpc` or core tests):

```bash
pip install "GPyc[plot]"        # or: pip install matplotlib
pip install "GPyc[emukit]"      # CIP-0061 Emukit BO surrogate smokes
pip install pods jupyter        # notebooks / examples
# or: pip install -e "python/[plot,examples,test]"
```

### Emukit BO surrogate ([CIP-0061](../cip/cip0061.md) / [REQ-0026](../requirements/req0026_emukit-downstream-harness.md))

`gpc.emukit.GPcModelWrapper` duck-types Emukit’s `IModel` over `GPRegression` / `SparseGPRegression`. Emukit stays optional; default unit / wheel CI skips via `pytest.importorskip("emukit")`.

```python
import numpy as np
from gpc.emukit import GPcModelWrapper, GPcBayesianOptimization
from emukit.core import ContinuousParameter

X = np.random.rand(5, 1)
Y = np.sin(3 * X)
model = GPcModelWrapper.from_regression(X, Y)
model.optimize()
# Or the Emukit GPy-example mirror (Matérn-5/2 + EI/PI/NLCB):
bo = GPcBayesianOptimization([ContinuousParameter("x", 0, 1)], X, Y)
bo.run_optimization(lambda x: x**2, num_iterations=5)
```

Optional smokes mirror Emukit’s GPy integration test and (when GPy is installed) run it side-by-side: `pytest python/release_validation/emukit_smokes -m emukit`.

```python
import numpy as np
import gpc

X = np.array([[1.0, 2.0], [3.0, 4.0]])
m = gpc.Matrix.from_numpy(X)
assert m.rows == 2 and m.cols == 2
np.testing.assert_allclose(m.to_numpy(), X)
```

## Interactive help (CIP-002F)

Public constructors and methods carry docstrings for normal Python tooling:

```python
import gpc
help(gpc.GPRegression)
help(gpc.kern.RBF)
m = gpc.GPRegression(X, Y)  # after you have X, Y
help(m.optimize)
```

GPy → `gpc` porting narrative remains in [`docs/gpy_side_by_side.md`](docs/gpy_side_by_side.md) (markdown, not a substitute for `help()`).

## FTC `GPRegression`

GPy-shaped form (preferred for porting):

```python
import numpy as np
import gpc

X = np.linspace(0, 1, 20)[:, None]
Y = np.sin(2 * np.pi * X) + 0.05 * np.random.randn(20, 1)

k = gpc.kern.RBF(1)  # CIP-0027: add Bias/White yourself if wanted; noise is likelihood.variance
m = gpc.models.GPRegression(X, Y, kernel=k)
m.set_by_path("rbf.lengthscale", 0.2)
m.optimize(iters=50)
mu, var = m.predict(X)                 # y_* (includes observation noise)
mu_f, var_f = m.predict_noiseless(X)  # f_* (CIP-0031)
```

Shorthand (CIP-0027): string kernels build **signal-only** compounds; observation noise is `likelihood.variance` (alias `Gaussian_noise.variance`). Bias/White are opt-in. Prefer **noisy** observations. `objective()` is **−log-likelihood** (SCG minimises it). `plot_1d(..., noiseless=True)` draws the latent band.

`optimize(messages=True)` shows a paramz-style live view **in place**: with `ipywidgets` (notebook / Colab) a progress bar + status + model HTML update like GPy; without widgets, a single Jupyter `display_id` cell; in a plain terminal, ANSI cursor rewrite. It does not stream C++ `Iteration:` / gradient-check dumps. Pass `callback=` for outer-iteration hooks. Install widgets via `pip install ipywidgets` or `gpc[examples]`.

- GPy porting fragment: [`docs/gpy_side_by_side.md`](docs/gpy_side_by_side.md)
- Tutorial map: [`docs/subset_checklist.md`](docs/subset_checklist.md)
- Native objective compare: `make test` builds `ref_ftc_objective`

### GPy ExpQuad → `gpc` (CIP-0024)

GPy’s lengthscale-first squared exponential is `ExpQuad`. Pass `kernel="eq"` (aliases `ExpQuad` / `expquad`) so compound paths use `ExpQuad.*` instead of `rbf.*`:

```python
m = gpc.GPRegression(X, Y, kernel="eq")
m.set_by_path("ExpQuad.lengthscale", 0.2)
m.optimize(iters=50)
```

Runnable sketch: [`examples/expquad_regression.py`](examples/expquad_regression.py). Same \(K_of_r\) as RBF; storage remains `inverseWidth` under the hood ([docs/param-paths.md](../docs/param-paths.md)).

### MLP / ReLU / arc-cosine (CIP-001D Phase F, CIP-0043)

Williams infinite-MLP (arcsin), the ReLU covariance and Cho–Saul arc-cosine:

```python
m = gpc.GPRegression(X, Y, kernel="mlp")       # mlp.weight_variance, bias_variance, variance
m = gpc.GPRegression(X, Y, kernel="relu")      # relu.weight_variance, bias_variance, variance
m = gpc.GPRegression(X, Y, kernel="arccos", arccos_order=0)  # or 1
```

`gpc.kern.ReLU(d, ARD=True)` is the ARD form. At unit parameters `ReLU` equals `0.5 * ArcCosine(order=1)`; the weight scale is absorbed by `variance`, so `weight_variance` and `variance` trade off. `kernel="relu"` is also accepted by `SparseGPRegression` (points, `weightspace`, `hermite`), `GPLVM` and `DeepGP` (per layer, including `reluard`). It has no psi statistics, so `BayesianGPLVM` (collapsed) refuses it with a typed error; use the SVI GP-LVM from the `bgplvm` CLI.

Defaults match GPy (`weight_variance=bias_variance=variance=1`). Large-magnitude inputs need an explicit scale (or standardised `X`); see [`examples/mlp_olympic.ipynb`](examples/mlp_olympic.ipynb).

## Sparse `SparseGPRegression`

```python
Z = np.linspace(0.05, 0.95, 8)[:, None]
m = gpc.SparseGPRegression(X, Y, Z)                 # approx="dtcvar" (default)
m = gpc.SparseGPRegression(X, Y, Z, approx="fitc")  # also "dtc"
m = gpc.SparseGPRegression(X, Y, Z, kernel="mlp")   # point inducing + MLP
# CIP-0028 weight-space ridges (MLP / ReLU / arccos; Z rows = M):
m = gpc.SparseGPRegression(
    X, Y, Z, kernel="mlp", inducing="weightspace", window_width=0.55
)
m.optimize(iters=50)
```

Inducing inputs `Z` (and weight-space ridge centres) are **free** by default (`inducing_fixed=False`, matching C++ `CGp`). Pass `inducing_fixed=True` to freeze a grid. For CIP-0028 ridges, free centres let the finite-\(M\) mean behave like a trainable bank of smoothed erf units. Global window width \(s\) defaults fixed; pass `learn_window_width=True` (with free inducing) to optimise a tied softness, or `learn_window_widths=True` / a length-\(M\) `window_width` array for per-unit \(s_m\) ([CIP-0032](../cip/cip0032.md)). Whitened \(s\) is bounded to \([0.05,1]\) (learned via a sigmoid map) so \(K_{uu}\) stays away from the \(s=\sqrt2\) singular regime. Weight-space compounds are one signal + optional white (no Bias); observation noise is `likelihood.variance` (alias `Gaussian_noise.variance`), same as FTC — sparse algebra keeps internal \(\beta = 1/\sigma^2\) (advanced `beta` path). Tutorial recipes prefer **DTCVAR**; FITC and DTC are available for parity with the C++ API / bench.

## Gradients (CIP-0069)

`GPRegression`, `SparseGPRegression` and `StateSpace` return the gradient that GPc trains with:

```python
x = m.opt_params()                  # (P,), transformed
g = m.log_likelihood_gradient()     # (P,), d log L / d x; objective() has gradient -g
names = m.opt_param_names()         # P names, e.g. 'kern.rbf.inv_lengthscale', 'beta'

m.checkgrad(tolerance=1e-5)                 # one random direction -> bool
m.checkgrad(verbose=True, tolerance=1e-5)   # table with a row per parameter
```

- Fixed parameters are left out, and tied parameters share one entry.
- `GPRegression` and `SparseGPRegression` also give the gradient by name, in the units of `parameter_tree()`. This is the form to compare with GPy:

  ```python
  d = m.parameter_gradients()   # {'rbf.lengthscale': array([...]), ..., 'likelihood.variance': array([...])}
  ```

  It has an entry for every value, including fixed ones and each tied member. Both forms include priors, so compare with `-m.objective_function_gradients()` in GPy if there are any. A prior on several tied members counts once for each; GPy counts it once.
- Names give the stored quantity, which is not always GPy's: an RBF kernel stores its inverse squared lengthscale, and a sparse model stores the noise precision `beta`.
- `checkgrad` has GPy's arguments and defaults. The default tolerance, 1e-3, is loose, so pass a smaller one.
- If `K_uu` is close to singular, GPc adds jitter that scales with the kernel variance and is not included in the gradient. Expect a relative difference of about 5e-7 in the variance entry.

## Deep GP (`DeepGP`, CIP-0035)

```python
m = gpc.models.DeepGP(X, Y, layers=2, hidden=1, num_inducing=10, chi=0.5)
m.optimize(iters=50, adam_lr=0.05, seed=1)
mu, var = m.predict(X)
m.save("deep.model")
m2 = gpc.models.DeepGP.load("deep.model")
# Probit / ordered finals: likelihood="probit" or "ordered"
# Finite-network bound: drop_residual=True (Nyström residual off)
```

Runnable sketch: [`examples/deepgp_sinc.py`](examples/deepgp_sinc.py). Native CLI: [`docs/tutorials/deepgp.md`](../docs/tutorials/deepgp.md).

## Plotting and notebooks

```python
from gpc.plot import plot_1d  # requires matplotlib
plot_1d(m, X, Y)
```

Examples (GPy-tutorial inspired where noted):

- [`examples/toy_1d_regression.ipynb`](examples/toy_1d_regression.ipynb) — basic GP + `predict` / `predict_noiseless`
- [`examples/sparse_gp_regression_1d.ipynb`](examples/sparse_gp_regression_1d.ipynb) — GPy `sparse_GP_regression_1D`
- [`examples/basic_kernels_compound.ipynb`](examples/basic_kernels_compound.ipynb) — `kern.*` compounds (CIP-0027 noise note)
- [`examples/expquad_regression.ipynb`](examples/expquad_regression.ipynb) — GPy `ExpQuad` path names
- [`examples/olympic_marathon.ipynb`](examples/olympic_marathon.ipynb) — needs `pods`
- [`examples/mlp_olympic.ipynb`](examples/mlp_olympic.ipynb) — RBF vs MLP (Phase F)
- [`examples/weightspace_ridge_1d.ipynb`](examples/weightspace_ridge_1d.ipynb) — points vs ridges (CIP-0028)

Native CLI/demos remain the primary share format ([CIP-0015](../cip/cip0015.md)). Plotting and `pods` stay **optional extras** (`gpc[plot]`, `gpc[examples]`), not core dependencies.

## GPLVM / Bayesian GPLVM / MRD

MAP GPLVM (`CGplvm`), collapsed Bayesian GPLVM (`CBayesGplvm`, CIP-0017), and MRD (`CMrd`, CIP-0018):

```python
Y = ...  # N×D observations
m = gpc.models.GPLVM(Y, input_dim=2)                 # RBF+Bias+White (CLI default)
m.optimize(iters=50)
X = m.latent_mean()                                  # N×q
mu, var = m.predict(X)

m = gpc.models.BayesianGPLVM(Y, input_dim=2, num_inducing=10)  # RBF-ARD
m.optimize(iters=50)
mu_x, s_x = m.latent_mean(), m.latent_variance()

# Multi-view: aligned Y_v (same N), per-view RBF-ARD (GPy MRD default)
m = gpc.models.MRD([Y0, Y1], input_dim=3, num_inducing=10)
m.optimize(iters=50)
fac = m.factorize_space(threshold=0.05)  # shared / private0 / private1
```

Defaults follow GPy’s `kern.RBF` (not `ExpQuad` path names). Native tutorials remain the verified share format ([gplvm_oil100](../docs/tutorials/gplvm_oil100.md), [bgplvm_oil100](../docs/tutorials/bgplvm_oil100.md), [mrd](../docs/tutorials/mrd.md)).

## Later / not in the Python notebook subset yet

Notebook ports of the oil / SVI GPLVM / MRD tutorials are still outstanding. Other GPy-online topics we have **not** mirrored as `gpc` notebooks (coregionalization, sparse EP / IVM, SVGP, SVI BGPLVM, Poisson/hetero/HMC) are listed with owning CIPs in [`docs/subset_checklist.md`](docs/subset_checklist.md). Deep GP is available as `gpc.models.DeepGP` ([CIP-0035](../cip/cip0035.md)). SVI Bayesian GPLVM remains CLI-first today (`./bgplvm --inference svi`); see [docs/tutorials/bgplvm_svi.md](../docs/tutorials/bgplvm_svi.md) and backlog `2026-11-20_cip0030-phase4b-python-facade`.

## Posterior samples of hyperparameters (CIP-003B / REQ-001C)

`gpc.inference` draws Hamiltonian Monte Carlo samples of the free hyperparameters of `GPRegression`, `SparseGPRegression` (sparse models need fixed inducing points), `BayesianGPLVM` and `MRD`. A prior on `rbf.lengthscale` is stated on the lengthscale and samples are reported as lengthscales; `rbf.inv_lengthscale` puts the prior on the stored inverse width instead. An improper target (a sampled parameter without a prior) is refused unless `allow_improper=True`.

For `BayesianGPLVM` and `MRD` the target is the variational bound as a function of the hyperparameters, with q(X) and the inducing inputs held at their current values (optimise first). That is a generalised posterior, not a posterior over q. MRD paths carry a view prefix (`view0.lengthscale`); `likelihood.variance` sets one prior for all views. Mini-batch models (`DeepGP`, SVGP, stochastic Bayesian GPLVM) are refused: their noisy ELBO breaks the accept step.

```python
import gpc
m = gpc.models.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
for path in ("rbf.lengthscale", "rbf.variance", "likelihood.variance"):
    gpc.inference.set_prior(m, path, "gamma", 2.0, 1.0)
res = gpc.inference.hmc(m, num_samples=2000, burn_in=300)
res.to_csv("samples.csv")   # same layout as `gp sample`
```

