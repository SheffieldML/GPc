---
author: "Neil Lawrence"
created: "2026-11-26"
id: "003E"
last_updated: "2026-12-03"
status: "Closed"
compressed: false
related_requirements: ["0002"]
related_cips: ["002A", "003A", "0035", "0036"]
tags:
- cip
- likelihood
- noise
- multiclass
- deepgp
- svgp
title: "Multi-class likelihoods (robust-max, softmax) for SVGP and deep GP"
---

# CIP-003E: Multi-class likelihoods (robust-max, softmax) for SVGP and deep GP

> CIPs describe HOW to achieve requirements (WHAT). REQ-0002 covers runnable verification.

## Status

- [x] Proposed - Initial idea documented
- [x] Accepted - Approved, ready to start work
- [x] In Progress - Actively being implemented
- [x] Implemented - Code changes complete (Phases 1–7; 2026-11-27)
- [x] Closed - Verified and merged (2026-12-03; status catch-up — all phase backlog Completed on main via #159–#161)
- [ ] Rejected - Will not be implemented
- [ ] Deferred - Postponed

## Summary

Add K-class likelihoods (robust-max, then softmax) to GPc by changing the likelihood contract once, across the library, instead of adding a hook to one model. `CNoise` gains a block size (coupled output columns per datum; 1 for every existing likelihood), block oracles whose defaults are the existing per-element code, and a capability set, so that each inference engine (SVGP, Laplace, EP, IVM, PPA, samplers, prediction, I/O, Python) either supports a likelihood or refuses it with a clear error.

## Motivation

GPc has Gaussian, probit, ordered, and (CIP-003A) skew, Student-t, Poisson, binomial, exponential and gamma likelihoods; none handles more than two unordered classes. CIP-0036 deferred multi-class. The MNIST deep-GP experiment therefore regressed ±1 one-hot targets with a Gaussian likelihood and formed class probabilities by Monte Carlo over per-class Gaussians. That is a baseline, not a proper classifier: its NLL is not comparable with the MLP and conv-net baselines, and the Gaussian noise model has no reason to calibrate. Robust-max has an exact one-dimensional quadrature for its expectation and is the likelihood used in the GPflow multi-class models, so it is the natural first target.

## Detailed Description

### What the whole library assumes today

Every consumer of `CNoise` assumes one likelihood term per element: observation y_ij depends on latent f_ij only. That assumption is spread across the library, not confined to SVGP:

| Consumer | How it touches the likelihood | Per-element assumption |
|---|---|---|
| `CSvgp`, `CDeepGp` final layer | `expectedLogLikelihood(y, mu, var, gMu, gVar)` | scalar marginal in, scalar gradients out |
| `CLaplaceInference` | `ndlnoise::laplacePointDerivs` (log p, d1, diagonal W, dW/df) | W is a diagonal vector |
| `CEpInference` | cavity moments, site (tau, v) as N×1 vectors | one Gaussian site per element |
| `CIvm`, `CPpa`, `CSparsePpa`, `CGp`, `CGplvm` (ADF; see `cip/cip003E/call-site-audit.md`) | `getNuG`, `updateSites`, `getGradInputs` per (i, j) | per-element site updates |
| `CHmc` / variational HMC | pointwise log-density | scalar |
| `CInterchange`, streams, `.mat` I/O, Python `gpc.likelihoods`, the type-string factory in `CNoise.cpp` | type string and parameter blocks | assumes the known zoo |

A multi-class likelihood breaks the assumption in a specific way: the K latents of one datum share one observation. A hook added to `CSvgp` would fix one row of this table and leave the others silently wrong. The design below changes the model of the likelihood once and states what each consumer does with it.

### Principle: the datum is a block, and per-element is the block of size one

A likelihood term is a function p(y_i | f_i) where f_i is a block of `blockSize()` latents drawn from the output columns. Existing likelihoods have blockSize 1. Robust-max and softmax have blockSize K, equal to the number of output columns.

Targets stay N × K one-hot (this is how the oil data is already stored and how `CNoise` stores `py`). That keeps `nProcesses`, `getOutputDim()`, bias/scale vectors, `CGp` and `CSvgp` dimension logic, and every existing stream and fixture unchanged. Integer labels are converted to one-hot at the boundary (loader, `setTarget`, Python façade), never inside inference.

### Interface: block oracle first, per-element as the default case

`CNoise` gains a small block-oracle contract. Each member has a default that reduces to the existing per-element virtuals, so no existing likelihood changes.

```cpp
// Consecutive output columns forming one coupled block (1 = independent).
virtual unsigned int blockSize() const { return 1; }

// Capabilities, so each inference can refuse clearly instead of guessing.
enum Capability { CapExpectedLogLik = 1, CapPointDerivs = 2,
                  CapCavityMoments = 4, CapPredictive = 8 };
virtual unsigned int capabilities() const;   // default: derived from what the
                                             // element-wise virtuals implement

// Block oracles (default: loop the element-wise virtuals over the block).
virtual double expectedLogLikelihoodBlock(const double* y, const double* mu,
    const double* var, double* gMu, double* gVar) const;          // VI
virtual double pointDerivsBlock(const double* y, const double* f,
    double* g, CMatrix& negHessian, CMatrix* dHdf) const;         // Laplace
virtual void cavityMomentsBlock(const double* y, const double* mu,
    const double* var, unsigned int j0,
    double* dlogZdMu, double* dlogZdVar) const;                    // EP / ADF (log Z oracle arrives with block EP, Phase 2)
virtual void   predictBlock(const double* mu, const double* var,
    double* prob) const;                                           // out()
```

At `blockSize() == 1` the code takes exactly the current paths, which are the oracle defaults. There is one code path and one regression surface, not a parallel multi-class branch.

### What each consumer does

- **`CSvgp` / `CDeepGp`:** the data term, CVI natural-gradient sites and `elboGrad*` loop over blocks and call `expectedLogLikelihoodBlock`. Sites remain per element (gMu, gVar) because q(f) is factorised over output columns.
- **`CLaplaceInference`:** needs the block Hessian. Softmax has a structured negative Hessian (diag(pi) minus pi pi^T), so `pointDerivsBlock` returns it as a small matrix and Laplace solves a block-diagonal W. Robust-max is not twice differentiable at ties and reports no `CapPointDerivs`; Laplace checks the capability and errors with a message naming the likelihood.
- **EP, ADF, IVM, PPA, sparse PPA, `CGp` sites (in scope):** these work with one Gaussian site per latent, N × K sites for K classes, which is the storage `CIvm`/`CNoise` already use for multi-output models (`updateSites(m, beta, ..., g, nu, index)` runs over output columns). Sites stay diagonal across the K latents of a datum. The likelihood supplies block cavity moments: from cavity marginals N(mu_k, v_k) it returns log Z and the derivatives dlogZ/dmu_k, dlogZ/dv_k for k = 1..K, and the existing identities give the new per-latent mean and variance (mean_k = mu_k + v_k dlogZ/dmu_k; var_k = v_k + v_k^2 (2 dlogZ/dv_k - (dlogZ/dmu_k)^2)). This is the factorised-site multi-class EP of Kim and Ghahramani (2006). Given diagonal sites, the posterior over the K latents is K independent solves, so `CEpInference` generalises from N×1 to N×K sites with K prior Gram matrices (shared or per-class kernel) and a single coupled step, the moment match. ADF in `CIvm`/`CPpa`/`CSparsePpa`/`CGp` uses the same oracle. IVM point selection sums the per-latent entropy changes (`entropyChangeAdd`) over the block; this is a documented choice, tested against single-class selection at K = 1. Likelihoods without `CapCavityMoments` are refused with an error naming both.
- **Variational HMC and samplers:** use the expected or pointwise log-density through the same oracle once `CapExpectedLogLik` or `CapPointDerivs` is declared.
- **Prediction:** `CNoise::out(yPred, probOut, mu, var)` and `likelihoods(...)` route through `predictBlock`, so `CGp`, `CSvgp`, the CLI tools and Python return class probabilities from one place.
- **I/O and interchange:** stream fields are versioned; `CInterchange` rejects unknown likelihoods with an explicit message as it does today, and gains a categorical mapping only once the JSON schema defines one.
- **Python:** `gpc.likelihoods.RobustMax(K, eps)` and `Softmax(K, samples)`; `DeepGP(..., likelihood='robustmax'|'softmax')` through the existing `wrap_deepgp` branch.
- **Factory and CLI:** the type-string factory in `CNoise.cpp` and `CClctrl` gain `robustmax` and `softmax`, so command-line tools and `.model` round-trips work.

### The two likelihoods

**Robust-max** (Hernandez-Lobato et al., 2011). p(y = c | f) is 1 - eps if c is the argmax of f, else eps / (K - 1). With independent Gaussian marginals, P(c = argmax) = integral N(u | mu_c, v_c) prod_{k != c} Phi((u - mu_k) / sqrt(v_k)) du, by Gauss-Hermite quadrature at O(K Q) per datum, with analytic gradients in mu and var. Z = (1 - eps) P_c + eps/(K - 1) (1 - P_c), so cavity moments follow from the same quadrature and its derivatives. Declares `CapExpectedLogLik | CapCavityMoments | CapPredictive`. K = 2 reduces to probit, an exact check.

**Softmax.** E_q[log softmax_c(f)] by S reparameterised samples with common random numbers (seed fixed per call, so finite differences are meaningful). Cavity moments use the same sampled estimator (K-dimensional quadrature is feasible only for small K); EP with sampled moments is stochastic, so it needs fixed seeds per call, damping, and a looser convergence test, and the CIP does not claim monotone EP convergence for softmax. Declares `CapExpectedLogLik | CapPointDerivs | CapCavityMoments | CapPredictive`. Stochastic inside the ELBO and EP; documented and shown in `display`.

### Tenet alignment

- *Compose through interfaces:* one contract on `CNoise`, with capabilities; no special case in any model.
- *Flexibility without a performance tax:* block size 1 runs the existing loops; blocks use small stack arrays, no per-datum heap traffic.
- *Assert and verify:* asserts that blockSize divides the output columns and K matches; capability refusals instead of silent wrong answers; each oracle verified against a reference and finite differences.
- *Interoperate with the ecosystem:* versioned streams, GPflow reference fixtures, one-hot targets as the existing data already uses.

## Implementation Plan

1. **Audit and contract:** list every `CNoise` call site (the table above, regenerated by grep and kept in the CIP) and add `blockSize()`, `capabilities()` and the block oracles with element-wise defaults. No behaviour change; the full existing test suite must pass unchanged.
2. **Block EP and ADF:** generalise `CEpInference` sites to N×K, ADF in `CIvm`/`CPpa`/`CSparsePpa`/`CGp` through `cavityMomentsBlock`, and IVM selection over blocks; capability refusals for likelihoods without `CapCavityMoments` or `CapPointDerivs`.
3. **SVGP and deep-GP dispatch** through the block oracle.
4. **`CRobustMaxNoise`:** quadrature, gradients, eps, versioned stream I/O, `display`, factory entry, `out`/`predictBlock`.
5. **`CSoftmaxNoise`** with common-random-number sampling and `pointDerivsBlock`; Laplace block-W support.
6. **Boundaries:** label-to-one-hot conversion in loaders and Python; `wrap_likelihood` / `wrap_deepgp`; CLI factory.
7. **Experiments:** K-class synthetic example and MNIST deep GP against the Gaussian one-hot baseline.

Backlog tasks are created once this CIP is Accepted.

## Backward Compatibility

Existing likelihoods and models are unaffected: `isRowCoupled()` defaults to false and the per-element path is unchanged. New `.model` fields are versioned.

## Testing Strategy

- **No-regression gate:** after phases 1 and 3, `testNoise`, `testNoiseBatched`, `testNoiseInLikelihood`, `testLikelihoodZoo`, `testCGp`, `testEp`, `testIvm*`, `testPpa`, `testSvgp`, `testDeepGp` and `testSviBayesGplvm` pass with identical numbers.
- **Default-oracle equivalence:** for every existing likelihood, the block oracle at blockSize 1 equals the element-wise virtuals to 1e-12.
- **Reference values:** robust-max P(c = argmax) against brute-force Monte Carlo and high-order quadrature; K = 2 against `CProbitNoise` expected log-likelihood and gradients; a K = 3 fixture from GPflow `RobustMax` under `testdata/`, with its generating script in the repo.
- **Gradients:** finite-difference check of (gMu, gVar) and of eps per datum; `checkGradients` on the full SVGP and deep-GP objective with each new likelihood; fixed seeds for softmax.
- **Block EP / ADF:** at K = 1 and blockSize 1 EP, IVM, PPA numbers are identical to current fixtures; for robust-max K = 2 EP matches probit EP (`testEp` fixtures); K = 3 EP against a GPflow/GPy-style reference or brute-force numerical tilted moments (the tilted moments themselves checked against quadrature to 1e-8); EP site and log Z gradients by finite differences; IVM block selection reduces to the single-class rule at K = 1. Softmax EP uses fixed seeds and a statistical tolerance.
- **Capability refusals:** a likelihood lacking `CapCavityMoments` is rejected by EP/ADF, and one lacking `CapPointDerivs` (robust-max) by Laplace, each with the documented error; softmax Laplace is checked against a finite-difference mode and Hessian.
- **Invariants:** class probabilities sum to one; eps in (0, 1); blockSize divides the output columns; one-hot rows have exactly one 1.
- **I/O:** `.model` round-trip with `equals` at `ndlutil::MATCHTOL`; old-stream loading unchanged.
- **Gate:** everything builds and runs under `make` on this machine.

## Related Requirements

- REQ-0002 (runnable verification).

## Implementation Status

- [x] Call-site audit and block-oracle contract (no behaviour change) — Phase 1
- [x] Block EP (N×K sites), ADF in IVM/PPA/sparse PPA/CGp, capability refusals — Phase 2. Also: GPy-convention probit mode (`setGpyMode`); `CGp` EP always via the block engine; `CGp` Laplace for D scalar-block outputs. Convention: the default probit is a step function on f+ε with the softener as White in K (IVM/ADF); GPy mode is Φ(y f) on f (σ²=1). Open: GPy mode is not serialised.
- [x] SVGP and deep-GP dispatch — Phase 3 (`expectedLogLikBatch`; `testSvgpBlock`; coupled-block FD in `testDeepGp`)
- [x] `CRobustMaxNoise` and verification — Phase 4 (`testRobustMax`; fixture `testdata/robustmax`). P(argmax) by composite Gauss–Legendre with breakpoints at the Φ transitions (fixed Gauss–Hermite is inaccurate for small variances); ε is a fixed hyperparameter; capabilities are expected log-lik, cavity moments, predictive (no Laplace). The fixture is an independent stdlib Simpson reference, not GPflow output (GPflow was unavailable). Finding: EP on non-log-concave robust-max clamps site precisions at the floor when labels conflict with the prior, and the EP gradient is then not stationary; the EP gradient check uses clean labels. Robust-max marginal likelihood is flat in kernel amplitude, so the check perturbs the lengthscale.
- [x] `CSoftmaxNoise`, Laplace block W — Phase 5 (`testSoftmax`, `testCGpSoftmaxLaplace` in `testEp`). Sampled quantities use a fixed set of S antithetic standard-normal draws per object (portable xorshift + Box–Muller, seed in the `.model`), so every estimate is a deterministic function of (mu, var) and its gradients are exact derivatives of the estimate. `cavityMomentsBlock` is the exact gradient of the sampled `logZBlock`. `CLaplaceInference::runBlock` solves the stacked (N·b) system with A = K⁻¹ + W (dense, O((N·b)³); the structured Rasmussen & Williams 3.4 form is a later optimisation); at blockSize 1 it equals the scalar solver. `dNegHessian` for blockSize b is a (b·b)×b matrix, entry (a·b+c, d) = dW_ac/df_d. `CGp::setLaplaceInference` now accepts coupled blocks (one runBlock per group of b outputs). Coverage added afterwards: softmax EP dL/dK vs FD (needs eta = 1; eta < 1 is fractional EP and its gradient differs), ADF `getNuG` on coupled blocks, and SVGP end to end with softmax and robust-max (gradients vs FD to 1e-8, full batch and minibatch). Finding: CVI on a non-log-concave likelihood (robust-max) can produce an indefinite precision target, so `CSvgp::naturalGradientStep(At)` now halves the step until q stays proper (unchanged for log-concave likelihoods). Robust-max CVI still ascends only overall (single-step ELBO drop up to 8e3 in the test), so gradient-based optimisation is the recommended route for it.
- [x] Loaders, Python, factory/CLI — Phase 6 (`oneHotLabels`, `gpc.likelihoods.RobustMax`/`Softmax`, `DeepGP(..., likelihood=...)`, `deepgp` CLI; `gp`/`ivm` CLIs left out of scope)
- [x] K-class example and MNIST comparison

## References

- Hernández-Lobato, Lobato and Dupont (2011), Robust multi-class Gaussian process classification.
- Hensman, Matthews and Ghahramani (2015), Scalable variational Gaussian process classification.
- CIP-0036 (multi-class deferred), CIP-003A (likelihood zoo), CIP-002A (SVGP).


## Phase 6 results (2026-11-27)

- **Boundary.** `ndlnoise::oneHotLabels(labels, K)` and `labelsFromOneHot` are the only place integer labels become N x K one-hot. It accepts N x 1 integers (K inferred as max + 1 if not given) or an existing one-hot block, and rejects negative, fractional, out-of-range and non-one-hot input. The deepgp CLI and the Python `DeepGP` call it; nothing inside the library sees integer class labels.
- **CLI.** `deepgp learn --likelihood gaussian|robustmax|softmax [--num-classes K] [--robustmax-eps e] [--softmax-samples S]`. Centring is skipped for the multi-class likelihoods. `scripts/smoke_deepgp.sh` trains both from a three-class CSV and checks the `display` output.
- **`.model` round trip.** `CDeepGp` now owns its likelihood (`adoptLikelihood`) and writes it as an optional trailing `hasLikelihood` block via the existing `writeNoiseToStream` / `readNoiseFromStream` factory, so `robustmax` and `softmax` (and any other `CNoise`) survive save and load. Files written before this change have no block and load as Gaussian, as before. The likelihood is installed before the stochastic parameters are restored because it changes the free parameter set. Verified: stochastic parameters and the fixed-seed ELBO are identical after a round trip for both likelihoods (`testDeepGp`).
- **Python.** `gpc.likelihoods.RobustMax(K, eps)` and `Softmax(K, num_samples, seed)` with `expected_loglik` and `predict_proba` (both evaluated by the C++ oracles through `_gpc.multiclass_*`) and a closed-form `logpdf`; `DeepGP(..., likelihood='robustmax'|'softmax'|instance, num_classes=)`, `predict_proba`, and `load` restoring the likelihood type. Tests: `python/tests/test_multiclass.py` (oracle versus closed form as the variance vanishes, probabilities sum to one, train/save/load, label errors).
- **Not done.** The `gp` and `ivm` command lines do not take the multi-class likelihoods; Laplace and EP at the model level need `CGp` object construction, which is Python/C++ API only for now. `DeepGP.elbo()` is a Monte Carlo estimate with an advancing seed, so two calls differ; this is existing behaviour.


## CVI and non-log-concave likelihoods (2026-11-27)

**Status: CVI is unsupported for `CRobustMaxNoise`; use Adam (`natgrad_gamma = 0`).** This is a documented limitation, not a defect to fix in this CIP.

**Why.** The CVI step moves \(q(\mathbf v)\) towards a target with natural parameters (prior + likelihood sites). The site precision of datum \(i\) is \(\alpha_i=-2\,g^{v}_i\), where \(g^v_i\) is the derivative of the expected log-likelihood with respect to the marginal variance. The target precision is \(I+\sum_i\alpha_i\,\mathbf a_i\mathbf a_i^\top\).

- Log-concave likelihoods (Gaussian, probit, softmax, ordered, Poisson with a log link) give \(\alpha_i\ge0\). The target is a valid Gaussian, interpolating towards it with \(\gamma\le1\) keeps \(q\) valid, and the steps behaved monotonically in our tests (softmax: strictly monotone).
- Robust-max is not log-concave: its expected log-likelihood is nearly flat away from the argmax boundary and changes sharply at it, so \(g^v_i\) takes either sign. Then \(\alpha_i<0\) is possible, the target precision can be indefinite, and nothing guarantees that a step ascends the ELBO. The ascent argument for natural-gradient steps (mirror descent on the exponential-family mean parameters, Khan and Rue) needs the log-concave structure that is absent here.

**What we observed.** `testSvgpBlock` (N = 30, M = 6, K = 3). Unmodified CVI threw "matrix non positive definite". After `CSvgp::naturalGradientStep(At)` was changed to halve \(\gamma\) until the interpolated precision is positive definite, CVI runs, and the ELBO improves overall (-106.07 to -18.22), but not monotonically; the worst single-step drop was about 8e3. Softmax with the same code is strictly monotone (-45.69 to -17.54).

**What the halving does and does not do.** It keeps \(q\) a proper Gaussian. It does not make the step an ascent step. We have *not* diagnosed the 8e3 drop; a plausible cause (untested) is a halved step landing near a singular precision, so that the variance and the expected log-likelihood change violently. The test therefore asserts only overall improvement for robust-max.

**Untried remedies, if this is ever needed.** (1) Clip \(\alpha_i\) at zero (keep the positive part of the curvature, as in Gauss-Newton or variational online Newton updates), which keeps the target valid by construction. (2) A line search on the full-batch ELBO. Neither is implemented. Decision (2026-11-27): leave as is.

**Where this applies.** Any `CStochasticOptimisable` that uses the CVI step with a coupled or non-log-concave likelihood: `CSvgp` (CIP-002A), `CDeepGp` final layer (CIP-0035, `natgrad_gamma`), and `CSviBayesGplvm` if a non-log-concave likelihood is ever added (CIP-0030 uses Gaussian, probit and ordered, all log-concave). The CIP-002A statement that every likelihood except NCNM qualifies was too generous and has been amended; Student-t is also not log-concave and its use with CVI has not been examined. The Phase 7 robust-max example uses Adam alone.

## Phase 7 results (2026-11-27)

Examples: `python/examples/deepgp_multiclass.py` (K=4 spirals, 3 repeats) and `python/examples/deepgp_mnist.py`. All runs use Adam (`natgrad_gamma=0`).

MNIST, reduced setting: 5000 training and 10000 test images, 30 whitened PCA components, two-layer deep GP (RBF, hidden width 10), M=100 inducing points, batch 500, 1000 iterations, Adam lr 0.02, one seed.

| Likelihood | Test accuracy | Test NLL | Train time (s) |
|---|---|---|---|
| Gaussian one-hot (baseline) | 0.9564 | 0.3120 | 49 |
| Robust-max, ε=0.01 | 0.9382 | 0.2522 | 168 |
| Robust-max, ε=0.10 | 0.9337 | 0.3110 | 176 |
| Softmax (Monte Carlo) | 0.9349 | 0.2155 | 69 |

Findings:

- The Gaussian one-hot baseline has the best accuracy but the worst or equal-worst NLL. Its class probabilities come from Monte Carlo over per-class Gaussians, so they are not calibrated by construction.
- Softmax gives the best NLL. Robust-max with ε=0.01 is second on NLL. Both categorical likelihoods give up about 2 points of accuracy against the baseline in this short, single-seed run.
- Robust-max costs about 2.5 times the Gaussian time and 2.5 times the softmax time here, because of the block moment computation.
- On the K=4 spirals problem, softmax has the best NLL, and robust-max NLL depends on the fixed ε.

Caveats: single seed; reduced scale, not full MNIST; no MLP or convolutional baselines; accuracy differences of this size are not distinguished from optimisation noise without repeats; robust-max ε is fixed, not learned.

### 2026-12-03: Closed

All seven phase backlog tasks were already Completed and merged (`#159`–`#161` and earlier phase PRs). The CIP document still showed Accepted with Phase 6 unchecked; this closeout ticks Phase 6, marks Implemented/Closed, and records the intentional non-goals (`gp`/`ivm` multi-class CLI; CVI unsupported for robust-max).
