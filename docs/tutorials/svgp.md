# Tutorial: Stochastic Variational GP (SVGP)

CIP-002A adds `CSvgp`: an uncollapsed sparse variational GP with whitened
\(q(\mathbf{u})\), CVI-form natural gradients, and Adam on seeded minibatches.

Do not confuse this with `gpc.models.SVGP` (CIP-004C), which is a GPy-name
alias of collapsed `SparseGPRegression` / DTCVAR.

## CLI and stream (Phase 5)

Train a small Gaussian SVGP and write a `.model` stream:

```bash
make RELEASE=1 svgp
./svgp -s 1 learn -M 10 '-#' 50 --batch 32 --adam-lr 0.05 \
  --natgrad-gamma 0.5 -k rbf examples/sinc.svml sinc_svgp.model
./svgp display sinc_svgp.model
```

`baseType` / `type` are `svgp`. The stream stores \(X\), \(y\), inducing
parameters, \(\beta\), whitened \(q\), and the kernel. Round-trip is gated in
`testSvgp` (`crap_svgp_stream`).

Python thin façade (CIP-001D hook):

```python
import gpc
m = gpc.models.CSvgp(X, Y, Z, kernel="rbf", beta=25.0)
m.optimize(iters=100, batch_size=32, adam_lr=0.05, natgrad_gamma=0.5, seed=1)
mu, var = m.predict(Xtest)
m.save("sinc_svgp.model")
```

At very low noise (large \(\beta\)) the default natural-gradient step loses
accuracy, because it forms a Gram matrix. Use the LQ step instead with
`--natgrad-linalg lq` on the CLI or `natgrad_linalg="lq"` in Python. See
[numerics.md](../numerics.md).

## Starting from the data (CIP-0067)

The default kernel starts with a lengthscale of 1 and `beta` of 100, whatever the
data. Adam moves the lengthscale slowly, so a poor start can leave the fit far from
its best. For a new problem, estimate the start instead:

```bash
./svgp -s 1 learn -M 100 '-#' 1000 --batch 500 --adam-lr 0.02 \
  --start subset --inducing-tol 1e-6 \
  --natgrad-gamma 0.1 --natgrad-final 0.01 --natgrad-linalg lq --fix-inducing 1 data.svml out.model
```

```python
Y = Y - Y.mean(axis=0)
m = gpc.models.CSvgp(X, Y, X, start="subset", inducing_tol=1e-6, natgrad_linalg="lq")
m.optimize(iters=1000, batch_size=500, adam_lr=0.02,
           natgrad_gamma=0.1, natgrad_gamma_final=0.01, fix_inducing=True, seed=1)
```

- **Start.** `variogram` compares pairs of points and takes under a second. `subset`
  refines that with an exact GP on 1,000 random rows. Both replace `beta`. They work
  for `rbf`, `rbfard` and `matern32`, with Gaussian noise.
- **Inducing points.** With a tolerance, they are chosen once from the candidates by
  pivoted Cholesky. In Python, the rows of `Z` are the candidates, and in smooth
  problems far fewer may be kept. Points are discarded for good, so you are warned
  if the lengthscale later falls below half its starting value. Use this with a start
  from the data: if the starting lengthscale is far too long, the few points chosen may
  hide the pattern, and then the lengthscale does not fall and there is no warning.
- **Fixing them.** Adam moves inducing points by up to `adam_lr` per step in the units
  of `X`, which can spoil well-placed points. If fewer points were chosen than you allowed,
  hold them fixed with `--fix-inducing 1` or `fix_inducing=True`. If the limit was
  reached, there may be too few: allow more, or let them be learned.
- **Step size.** With minibatches, a constant step of 0.5 leaves \(q(\mathbf{u})\)
  following the last few batches. Decay it, and use batches of several hundred.
- **Jitter.** `--jitter-start` or `jitter_start` lowers the first jitter tried when
  \(K_{uu}\) does not factorise. It is seldom needed with chosen inducing points.

All of these are off by default. Evidence: [CIP-0067](../../cip/cip0067.md).

## Oracle (Phase 1)

With Gaussian noise, the full batch and step size \(\gamma=1\), one natural-gradient
step from the prior lands on the Titsias optimum and the ELBO matches `CGp`
DTCVAR `logLikelihood` to round-off:

```cpp
CSvgp sv(&kern, &X, &y, Z, beta);
sv.naturalGradientStep(1.0);
// sv.elbo() ≈ gp.logLikelihood() for the same Z / kern / beta
```

Run `make testSvgp && ./testSvgp` for the full gate (including singular \(K_{uu}\)).

## Gradients and Adam (Phases 2–3)

Hyperparameter / \(\mathbf{Z}\) / \(\beta\) gradients hold whitened \(q(\mathbf{v})\)
fixed and route through `CCholAdjoint`. Pack unconstrained parameters with
`getOptParams` / `setOptParams`, then:

```cpp
sv.setNatGradGamma(0.5);   // interleaved natgrad after each Adam step (log-concave likelihoods only; see below)
CAdam adam(0.05);
adam.setBatchSize(32);
adam.setSeed(42);
adam.setMaxIters(200);
adam.maximise(sv);
```

Same seed ⇒ identical trajectory. Progress hooks use
`sv.setProgressObserver(...)` (`StochasticOptimiserEvent`).

## Non-Gaussian (Phase 4 / CIP-003A)

```cpp
CProbitNoise noise(&y);
sv.setLikelihood(&noise);
sv.naturalGradientStep(0.2);  // warm up γ < 1 for non-conjugate
```

`CNoise::expectedLogLikelihood` is \(\mathbb{E}_q[\log p(y\mid f)]\) (Gauss–Hermite
for probit), distinct from ADF `logLikelihood(mu, var, y)`.

CIP-003A adds the same Gauss–Hermite VE surface for Student-t, Poisson, Binomial,
Exponential, Gamma, SkewGaussian, and SkewExponential — so SVGP / DeepGP can take
those likelihood strings when the façade constructs the matching `CNoise`. Dense
`CGp` fits of the same families use **Laplace** (`setLaplaceInference(true)` /
`gpc.models.GPRegression(..., inference="laplace")`), not the SVGP ELBO.

## Related

- CIP-002A, REQ-0015; likelihood zoo: [CIP-003A](../../cip/cip003A.md)
- Collapsed alternative: `CGp` DTCVAR / `gpc.models.SVGP` (CIP-004C alias)
- Sparse classification alternative: CIP-0026 PPA
- Smoke: `make RELEASE=1 run-svgp-smoke`
