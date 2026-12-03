# INLA-style hyperparameter integration (Laplace classification)

**GPy counterpart:** `GPy.inference.hyperparameters.INLAHyperparameters` (GPy CIP-0015)  
**GPc path:** FTC Bernoulli–probit with Laplace inference, then `CInlaHyperparameters` over kernel hyperparameters ([CIP-0044](../../cip/cip0044.md))

A Laplace fit at a single MAP for \(\theta\) understates predictive uncertainty once lengthscale and variance are unknown. INLA-style designs place a few Laplace fits around the mode of \(p(\theta\mid y)\) and mix the latent predictives.

## Build

```sh
make gp python-gpc
```

## Python

```python
import numpy as np
import gpc

rng = np.random.default_rng(1)
X = np.sort(rng.uniform(-3, 3, (25, 1)), axis=0)
Y = (rng.uniform(size=(25, 1)) < 1 / (1 + np.exp(-3 * np.sin(1.5 * X)))).astype(float)

m = gpc.models.GPClassification(X, Y, inference="laplace")
gpc.inference.set_prior(m, "rbf.lengthscale", "gamma", 2.0, 1.0)
gpc.inference.set_prior(m, "rbf.variance", "gamma", 2.0, 1.0)
m.optimize(iters=100)

mu_map, var_map = m.predict_noiseless(X)
inla = gpc.inference.inla(m, X, design="grid")
print(inla.design, inla.num_points, inla.effective_sample_size)
print("MAP mean |var|", float(np.mean(var_map)), "INLA mean |var|", float(np.mean(inla.variance)))

# Compare with HMC on the same target (CIP-003B)
hmc = gpc.inference.hmc(m, num_samples=400, burn_in=100, seed=2)
print(hmc.mean())
```

`inla` restores the model to the hyperparameter mode afterwards. Designs: `auto` (grid for up to three hyperparameters, else importance), `grid`, `ccd`, `importance`.

### Warm start

Each design point is a Laplace fit. Starting the inner solver at the MAP mode (the default after `fit` finds the mode once) avoids cold starts; on the 25-point problem above a cold restart per grid point is several times slower than warm-starting from the mode. Prefer `optimise=True` once, then reuse the fitted driver rather than rebuilding from scratch at every call.

## CLI

`gp inla` needs a **Laplace** `.model` (for example one written after a Python fit). Priors and the design are command-line flags:

```sh
./gp -s 1 inla -d grid \
    -p rbf.lengthscale=gamma:2,1 \
    -p rbf.variance=gamma:2,1 \
    examples/train.csv laplace.model gp_inla.csv
```

Output CSV columns are `x0,...,mean,variance` at the training inputs (or at `--test file`).

## How we check it

`testInlaHyperparameters` compares grid/CCD/importance mixtures with dense quadrature and checks restore-on-error. `benchmarkInlaGpy` / `cip/cip0044/` compare against GPy CIP-0015 on a shared Bernoulli problem. `python/tests/test_inla.py` covers the façade shapes, weights and the Laplace-only gate.
