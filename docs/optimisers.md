# Optimisers and `-#` / `max_iters` budgets

How GPc’s CLI `-#` / `setMaxIters` maps onto each driver, and how that relates to GPy/`paramz`.

## GPy / paramz (what “GPy standard” means)

`m.optimize(..., max_iters=N)` in GPy goes through `paramz.optimization.Optimizer`. The **docstring** often says `max_iters` is a maximum number of **function evaluations**. The **code** is optimiser-specific:

| Optimiser | paramz / SciPy behaviour |
|---|---|
| **L-BFGS-B** (`lbfgs` / `bfgs` in many examples) | `fmin_l_bfgs_b(..., maxfun=N, maxiter=N)` — **both** caps set to `N` |
| **SCG** | Outer loop `while iteration < maxiters` — **algorithm iterations**. `max_f_eval` is accepted by the SCG helper but is **not** what stops the loop in current paramz SCG |
| **TNC / simplex / …** | Their own SciPy `maxfun` / `maxiter` mappings |

So “converge to GPy” for L-BFGS means honouring a shared budget on **iterations and function evaluations**. For SCG, matching GPy means keeping an **iteration** budget (despite the misleading docstring).

GPy L-BFGS is still Fortran under SciPy; the **Python reverse-communication loop** enforces `maxiter` / `maxfun`. GPc uses Nocedal `lbfgs_` in `ndlfortran.f` the same way — the budget must live in the **C++** wrapper, not in the Fortran subroutine (which has no max-iter argument).

## GPc mapping (`-#` → `setMaxIters`)

| Driver (`-O`) | What `-# N` / `setMaxIters(N)` limits | Notes |
|---|---|---|
| `scg` (default) | **Algorithm iterations** | Matches paramz SCG. Each iteration may evaluate the objective/gradient more than once; we do **not** reinterpret `-#` as function evaluations (that would stop earlier than GPy SCG for the same `N`). |
| `conjgrad` | Algorithm iterations (and optional f-eval terminate flags) | Rasmussen-style CG |
| `graddesc` | Algorithm iterations | |
| `quasinew` / `lbfgs` | **Both** reverse-communication steps **and** function evaluations, capped at `N` | Matches GPy `opt_lbfgsb` (`maxiter=N`, `maxfun=N`) |

Help text historically said `-#` was “for scaled conjugate gradient”; it now applies to all drivers as in the table above.

## Why SCG stays iteration-based

Making SCG treat `-#` as function evaluations is easy mechanically (`funcEval` + break), but it would **diverge** from paramz SCG for the same numeric `max_iters`, and would change tutorial recipes (`-# 100` would mean fewer SCG steps). Prefer documenting GPy’s docstring vs SCG reality over changing SCG semantics.

If a hard **function-evaluation** cap is needed for SCG later, expose it explicitly (e.g. enable `setFuncEvalTerminate(true)` / `setMaxFuncEvals`) rather than overloading `-#`.

## Stochastic Adam and SVGP ([CIP-002A](../cip/cip002A.md))

Minibatch Adam (`CAdam`) maximises `CStochasticOptimisable` objectives. `CSvgp` interleaves CVI natural-gradient steps on whitened \(q(\mathbf u)\) (`setNatGradGamma`) with Adam on kernel / \(Z\) / \(\beta\). Same seed ⇒ identical trajectory. CLI: `./svgp`; tutorial: [tutorials/svgp.md](./tutorials/svgp.md).

## HMC ([CIP-003B](../cip/cip003B.md))

`CHmc` samples posteriors over any `COptimisable` free parameters (priors and transforms included). It reuses objective / gradient; tie groups ([CIP-0050](../cip/cip0050.md)) contribute one sampled coordinate each. Requirement: [REQ-001C](../requirements/req001C_posterior-samples-of-gp-hyperparameters.md).

## Elliptical slice sampling ([CIP-0053](../cip/cip0053.md) / [CIP-005A](../cip/cip005A.md))

`CEss` samples the training latents `f` of a dense FTC model at **fixed** hyperparameters. The target is `p(f | y, theta)`, with prior covariance equal to the kernel Gram (a mean function is passed separately; likelihood variance is not added to that Gram). Surfaces: `gp ess`, Python `gpc.inference.elliptical_slice`. Tutorial: [tutorials/ess_probit.md](./tutorials/ess_probit.md).

This is the conditional reference beside Laplace and EP. It is not [HMC](#hmc-cip-003b) over `theta`, and it is not a joint draw of `(f, theta)`. Sparse approximations, SVGP, and DeepGP are refused. Requirement: [REQ-0020](../requirements/req0020_posterior-samples-of-latent-functions.md).

**Multi-class ([CIP-005A](../cip/cip005A.md)).** Block likelihoods (softmax / robust-max) use the \(I_K\otimes K\) prior layout already shared with EP/Laplace multi-class. Python returns samples shaped `(S, N, C)`; gates live in `testEss` and `python/tests/test_ess.py`.

**ESS vs Laplace/EP harness ([CIP-0058](../cip/cip0058.md) / [REQ-0022](../requirements/req0022_ess-vs-approx-verification.md)).** `testEss` §7 loops CapPointDerivs families (probit, Poisson, Student-t, skew-Gaussian) over easy \(\theta\) rows and a hard-regime block (separable probit with large kernel variance, low-count Poisson, Student-t outliers, skew). Easy rows gate on absolute MAE. Hard rows gate latent mean on \(|\Delta\mu|/\mathrm{sd}_{\mathrm{ESS}}\) and variance on \(|\Delta v|/v_{\mathrm{ESS}}\) so scale cannot hide a large relative gap; predictive summaries stay absolute. Bands are Monte Carlo plus documented approximation slack — not `MATCHTOL`. A long-chain maintainer study found Laplace mean errors up to ~0.9 SD on separable probit and systematic under-variance; EP repairs means there but still under-vars. EP columns run when `CapCavityMoments` is set (probit, Poisson, Student-t after [CIP-0059](../cip/cip0059.md)); skew prints `SKIP EP`. Easy rows also compare [control-variable](#control-variable-mcmc-cip-0062) samples to Laplace/EP and to ESS ([CIP-0062](../cip/cip0062.md)). Extend the `ApproxRow` table in `testEss.cpp` to add designs or \(\theta\) settings.

**EP cavity moments for Poisson / Student-t ([CIP-0059](../cip/cip0059.md) / [REQ-0023](../requirements/req0023_ep-cavity-moments-elementwise-zoo.md)).** Both families advertise `CapCavityMoments` via Gauss–Hermite matching of \(Z=\mathrm{E}_{N(\mu,v)}[p(y\mid f)]\), with \(g_\mu=\partial\log Z/\partial\mu\) and \(g_v=\partial\log Z/\partial v\). `CGp::setEpInference(true)` accepts them on dense FTC; binomial / skew / gamma remain refused until their oracles ship.

## Control-variable MCMC ([CIP-0062](../cip/cip0062.md))

`CControlVar` is a second sampler for the same conditional \(p(\mathbf f\mid\mathbf y,\theta)\) as ESS (Titsias, Lawrence and Rattray, NIPS 2008). Each sweep proposes one control site \(f_{c_i}\) from its prior conditional, redraws \(\mathbf f\) from \(p(\mathbf f\mid\mathbf f_c')\), and accepts on the likelihood ratio alone. Control inputs \(\mathbf X_c\) are placed by minimising the residual prior trace \(G=\operatorname{tr}(\mathbf K_{ff}-\mathbf K_{fc}\mathbf K_{cc}^{-1}\mathbf K_{cf})\), then optionally grown during burn-in until the acceptance rate meets a target; after burn-in, \(\mathbf X_c\) and the factors stay frozen.

Surfaces: `CGp::controlVariableSample` (dense FTC, first delivery \(D=1\)), Python `gpc.inference.control_variables` (`ControlVarResult` with samples, log-likelihood, frozen `control_inputs`, `accept_rate`, `residual_trace_fraction`, CSV), and CLI `gp cvar` (same CSV layout as `gp ess`; placement knobs via `--trace-threshold` / `--target-accept` / `--num-control` / `--max-control`). Tutorial: [tutorials/control_variables_regression.md](./tutorials/control_variables_regression.md). The CIP-0058 easy-row harness adds a control-variable column beside ESS (CV vs Laplace/EP and CV vs ESS). Sparse / SVGP / DeepGP and \(D>1\) are refused. Multi-output Phase 5 stays deferred. Requirement: [REQ-0020](../requirements/req0020_posterior-samples-of-latent-functions.md) (second sampler) / [REQ-0022](../requirements/req0022_ess-vs-approx-verification.md) (independent MCMC column).

## Whitened joint HMC ([CIP-0057](../cip/cip0057.md))

`CWhitenedJointTarget` drives `CHmc` on the free state `(eta, theta)` with `f = mu + U^T eta` and kernel-only Cholesky `K = U^T U`. Site scores and a Cholesky VJP supply gradients. Surfaces: Python `gpc.inference.whitened_joint_hmc` (CSV: `eta`, recovered `f`, natural `theta`). Tutorial: [tutorials/whitened_joint_hmc.md](./tutorials/whitened_joint_hmc.md).

This is the Stan-style **joint** reference. It is not ESS at fixed `theta`, and it is not naive Gibbs (ESS then `theta|f`). Sparse / SVGP / DeepGP and block multi-class are refused in the first delivery; NUTS adaptation is deferred. Requirement: [REQ-0021](../requirements/req0021_joint-whitened-posterior-samples.md).

## Progress observers (CIP-001E)

Optimiser drivers emit typed `OptimiserEvent` values at **outer-iteration** and terminal boundaries via `notifyOptimiserEvent`. Callers can register `addOptimiserObserver(...)`.

**Live display** (when `setDefaultTextProgress(true)` and verbosity > 0):

- On a TTY (`stdout`/`stderr`), the default observer **rewrites a paramz-style model table in place** (ANSI cursor-up; Windows enables virtual terminal processing). `CGp` supplies the table via `progressSnapshot()` / `describe()`.
- On non-TTY sinks (pipes, files, test stringstreams), only **Start** and **terminal** frames are printed — no scrolling `Iteration:` spam.
- Force behaviour with `setInPlaceProgress(-1|0|1)` (auto / off / on).

**Durable log** (optional): `setOptimiserLogStream(&os)` appends one tab-separated line per event (`phase`, optimiser, iter, objective, …), independent of the live redraw. Use this when you need a record; keep the console for in-place display.

Events are **not** fired from inside `computeObjectiveVal` / `computeObjectiveGradParams`. Verbosity 0 keeps the live path silent (the log stream still records if set). Python `messages=` / `callback=` (CIP-001D Phase B2) bind the same observer and own their own in-place renderer.

## Related

- Implementation: `COptimisable::{scgOptimise,lbfgsOptimise,cgOptimise,gdOptimise}`
- Fortran: `ndlfortran.f` `SUBROUTINE LBFGS` (Nocedal)
- GPy entry: `GPy.core.GP.optimize` → `paramz.optimization.opt_lbfgsb` / `opt_SCG`
- CIP-001E / REQ-000F
