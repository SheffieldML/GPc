"""GPy reference for the CIP-0044 benchmark, using GPy's CIP-0015 INLA wrapper.

Run against a GPy checkout that contains GPy/inference/hyperparameters/inla.py (origin/main
after PR #1334):
    PYTHONPATH=<GPy checkout> python gpy_reference.py
Writes gpy_reference.txt as "name index value" lines (see compare_benchmark.py).

Setup matches benchmarkInlaGpy.cpp: RBF kernel, Bernoulli probit likelihood, Laplace inference,
exp transform on both positive parameters, Gamma(2, 1) (rate) priors on lengthscale and variance.
"""
import os
import numpy as np
import GPy
from GPy.core.parameterization.transformations import Exponent
from GPy.inference.hyperparameters.inla import INLAHyperparameters, _normalised_weights

here = os.path.dirname(os.path.abspath(__file__))
data = np.loadtxt(os.path.join(here, "benchmark_data.txt"))
X, Y = data[:, :1], data[:, 1:]
Xs = np.linspace(-3.5, 3.5, 8)[:, None]

# The transform must be exp so that u = log(theta) in both implementations. GPy's default is
# logexp, and set_prior() resets the constraint to logexp, so the priors go on first and the
# exp constraint is applied afterwards. The check below runs on the built model, not on the class.
k = GPy.kern.RBF(1)
k.lengthscale.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
k.variance.set_prior(GPy.priors.Gamma(2.0, 1.0), warning=False)
k.lengthscale.unconstrain()
k.lengthscale.constrain(Exponent())
k.variance.unconstrain()
k.variance.constrain(Exponent())
m = GPy.core.GP(X, Y, kernel=k, likelihood=GPy.likelihoods.Bernoulli(),
                inference_method=GPy.inference.latent_function_inference.Laplace())
m.optimizer_array = np.array([np.log(1.5), np.log(0.7)])  # order: variance, lengthscale
assert np.allclose([k.variance.values[0], k.lengthscale.values[0]], [1.5, 0.7]), \
    "GPy parameters are not exp(u); the reference would be in the wrong coordinates"

lines = []


def put(name, values):
    for i, v in enumerate(np.ravel(values)):
        lines.append(f"{name} {i} {float(v):.12g}")


def record(prefix, inla):
    mean, var = inla.predict_noiseless(Xs)
    put(f"{prefix}_n", [len(inla.weights)])
    put(f"{prefix}_ess", [inla.effective_sample_size])
    put(f"{prefix}_mean", mean)
    put(f"{prefix}_var", var)


# Grid first, with optimisation: it finds the mode and leaves the model there.
grid = INLAHyperparameters(m, design="grid").fit(optimize=True)
put("mode_lengthscale", [k.lengthscale.values[0]])
put("mode_variance", [k.variance.values[0]])
put("mode_u", grid.u_star)
put("logpost_mode", [grid._log_post(grid.u_star)])
record("grid", grid)

ccd = INLAHyperparameters(m, design="ccd").fit(optimize=False)
record("ccd", ccd)

imp = INLAHyperparameters(m, design="importance", n_samples=500, seed=0).fit(optimize=False)
record("importance", imp)

# Dense reference: 41 x 41 grid in the standardised space of the grid fit, as in
# cip/cip0015/check_inla_prototype.py.
span = np.linspace(-5, 5, 41)
Z = np.array([[a, b] for a in span for b in span])
U = grid.u_star + Z @ grid.L.T
lp = np.array([grid._log_post(u) for u in U])
ok = np.isfinite(lp)
w = _normalised_weights(lp[ok])
mus, vs = [], []
for u in U[ok]:
    m.optimizer_array = u
    mu, v = m.predict_noiseless(Xs)
    mus.append(mu)
    vs.append(v)
m.optimizer_array = grid.u_star
mus, vs = np.array(mus), np.array(vs)
W = w[:, None, None]
mean = (W * mus).sum(0)
var = (W * (vs + mus ** 2)).sum(0) - mean ** 2
put("dense_n", [ok.sum()])
put("dense_mean", mean)
put("dense_var", var)

with open(os.path.join(here, "gpy_reference.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("wrote gpy_reference.txt:", len(lines), "values; grid", len(grid.weights),
      "ccd", len(ccd.weights), "importance", len(imp.weights), "dense", int(ok.sum()))
