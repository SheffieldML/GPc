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
