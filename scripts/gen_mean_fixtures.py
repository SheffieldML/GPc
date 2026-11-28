#!/usr/bin/env python
"""Generate GPy reference fixtures for GPc mean functions (CIP-0042, Phase 0).

For each case we build a GPy ``GPRegression`` with a mean function, set every
parameter to a known value, and record the log marginal likelihood, the
gradient with respect to every parameter, and predictions at fixed test inputs.
We then optimise and record the optimum. GPc reproduces the first set exactly
(deterministic) and the second within a tolerance.

Files are plain text (CSV) so they are readable without MATLAB or matio.

Usage::

    PYTHONPATH=/path/to/GPy python scripts/gen_mean_fixtures.py [outdir]

The default output directory is ``testdata/mean``. A ``README.md`` there records
the GPy version and, when available, the git commit.
"""

from __future__ import annotations

import os
import subprocess
import sys
import zlib

import numpy as np

import GPy
from GPy import mappings as mp

SEED = 20261128
N, NTEST = 30, 12


def _data(q: int, d: int, rng: np.random.Generator):
    X = rng.uniform(-2.0, 2.0, size=(N, q))
    Xs = np.linspace(-2.5, 2.5, NTEST)[:, None] * np.ones((1, q))
    W = rng.normal(size=(q, d))
    b = rng.normal(size=d)
    Y = X @ W + b + 0.3 * np.sin(2.0 * X.sum(1, keepdims=True)) + 0.05 * rng.normal(size=(N, d))
    return X, Y, Xs


def _build_mean(kind: str, q: int, d: int, rng: np.random.Generator):
    if kind == "constant":
        return mp.Constant(q, d, value=rng.normal(size=d))
    if kind == "linear":
        m = mp.Linear(q, d)
        m.A[:] = rng.normal(size=(q, d))
        return m
    if kind == "additive":
        lin = mp.Linear(q, d)
        lin.A[:] = rng.normal(size=(q, d))
        con = mp.Constant(q, d, value=rng.normal(size=d))
        return mp.Additive(lin, con)
    raise ValueError(kind)


def _write(path: str, arr, header: str | None = None):
    arr = np.atleast_2d(arr)
    np.savetxt(path, arr, delimiter=",", fmt="%.17g", header=header or "", comments="# " if header else "")


def _case(outdir: str, name: str, kind: str, q: int, d: int):
    rng = np.random.default_rng(SEED + zlib.crc32(name.encode()) % 100000)
    X, Y, Xs = _data(q, d, rng)
    mean = _build_mean(kind, q, d, rng)
    kern = GPy.kern.RBF(q, variance=1.3, lengthscale=0.8)
    m = GPy.models.GPRegression(X, Y, kernel=kern, mean_function=mean, noise_var=0.05)

    cdir = os.path.join(outdir, name)
    os.makedirs(cdir, exist_ok=True)
    _write(os.path.join(cdir, "X.csv"), X)
    _write(os.path.join(cdir, "Y.csv"), Y)
    _write(os.path.join(cdir, "Xtest.csv"), Xs)

    def dump(tag: str):
        names = m.parameter_names_flat()
        with open(os.path.join(cdir, f"params_{tag}.csv"), "w") as f:
            f.write("name,value,gradient\n")
            vals = m.param_array
            grad = m.gradient
            for n, v, g in zip(names, vals, grad):
                f.write(f"{n},{v:.17g},{g:.17g}\n")
        with open(os.path.join(cdir, f"loglik_{tag}.csv"), "w") as f:
            f.write(f"{np.asarray(m.log_likelihood()).item():.17g}\n")
        mu, var = m.predict(Xs)
        mu_f, var_f = m.predict_noiseless(Xs)
        _write(os.path.join(cdir, f"predict_{tag}.csv"), np.hstack([mu, var]),
               header="predictive mean (D cols), predictive variance (D cols)")
        _write(os.path.join(cdir, f"predict_noiseless_{tag}.csv"), np.hstack([mu_f, var_f]),
               header="latent mean (D cols), latent variance (D cols)")
        _write(os.path.join(cdir, f"mean_at_test_{tag}.csv"), mean.f(Xs))

    dump("initial")
    m.optimize(messages=False, max_iters=500)
    dump("optimised")
    return m


def _sparse_case(outdir: str, name: str, kind: str, q: int, d: int, num_inducing: int):
    """DTCVAR (GPy VarDTC) with a mean function and fixed inducing inputs."""
    rng = np.random.default_rng(SEED + zlib.crc32(name.encode()) % 100000)
    X, Y, Xs = _data(q, d, rng)
    mean = _build_mean(kind, q, d, rng)
    Z = X[:: N // num_inducing][:num_inducing].copy()
    kern = GPy.kern.RBF(q, variance=1.3, lengthscale=0.8)
    m = GPy.models.SparseGPRegression(X, Y, Z=Z, kernel=kern, mean_function=mean)
    m.likelihood.variance = 0.05
    m.inducing_inputs.fix()

    cdir = os.path.join(outdir, name)
    os.makedirs(cdir, exist_ok=True)
    _write(os.path.join(cdir, "X.csv"), X)
    _write(os.path.join(cdir, "Y.csv"), Y)
    _write(os.path.join(cdir, "Xtest.csv"), Xs)
    _write(os.path.join(cdir, "Z.csv"), Z)

    def dump(tag: str):
        names = m.parameter_names_flat(include_fixed=True)
        p0 = m.param_array.copy()
        gpy_grad = m.gradient.copy()
        # GPy's analytic dL/dm in VarDTC disagrees with its own log likelihood (checked by
        # finite differences), so the reference gradient is the central difference of GPy's
        # log likelihood; GPy's reported value is kept for the record.
        fd = np.zeros_like(p0)
        for idx, n in enumerate(names):
            if "inducing" in n:
                continue
            h = 1e-6 * (1.0 + abs(p0[idx]))
            m.param_array[idx] = p0[idx] + h
            m._trigger_params_changed()
            lp = np.asarray(m.log_likelihood()).item()
            m.param_array[idx] = p0[idx] - h
            m._trigger_params_changed()
            lm = np.asarray(m.log_likelihood()).item()
            m.param_array[idx] = p0[idx]
            m._trigger_params_changed()
            fd[idx] = (lp - lm) / (2 * h)
        with open(os.path.join(cdir, f"params_{tag}.csv"), "w") as f:
            f.write("name,value,gradient,gpy_reported_gradient\n")
            for n, v, g, gr in zip(names, p0, fd, gpy_grad):
                if "inducing" in n:
                    continue
                f.write(f"{n},{v:.17g},{g:.17g},{gr:.17g}\n")
        with open(os.path.join(cdir, f"loglik_{tag}.csv"), "w") as f:
            f.write(f"{np.asarray(m.log_likelihood()).item():.17g}\n")
        mu, var = m.predict(Xs)
        mu_f, var_f = m.predict_noiseless(Xs)
        _write(os.path.join(cdir, f"predict_{tag}.csv"), np.hstack([mu, var]),
               header="predictive mean (D cols), predictive variance (D cols)")
        _write(os.path.join(cdir, f"predict_noiseless_{tag}.csv"), np.hstack([mu_f, var_f]),
               header="latent mean (D cols), latent variance (D cols)")
        _write(os.path.join(cdir, f"mean_at_test_{tag}.csv"), mean.f(Xs))

    dump("initial")
    # Bound the hyperparameters so the optimiser keeps K_uu positive definite, then free them
    # so the recorded gradients are in raw parameter units.
    m.rbf.lengthscale.constrain_bounded(0.4, 3.0)
    m.rbf.variance.constrain_bounded(0.05, 10.0)
    m.likelihood.variance.constrain_bounded(1e-3, 5.0)
    m.optimize(messages=False, max_iters=500)
    m.rbf.lengthscale.unconstrain()
    m.rbf.variance.unconstrain()
    m.likelihood.variance.unconstrain()
    dump("optimised")


def _svgp_case(outdir: str, name: str, kind: str, q: int, d: int, num_inducing: int):
    """GPy SVGP (Gaussian likelihood, fixed Z, random q(u)) with a mean function: full batch and a minibatch."""
    from GPy.util import choleskies

    rng = np.random.default_rng(SEED + zlib.crc32(name.encode()) % 100000)
    X, Y, Xs = _data(q, d, rng)
    mean = _build_mean(kind, q, d, rng)
    Z = X[:: N // num_inducing][:num_inducing].copy()
    kern = GPy.kern.RBF(q, variance=1.3, lengthscale=0.8)
    m = GPy.core.SVGP(X, Y, Z, kern, GPy.likelihoods.Gaussian(variance=0.05), mean_function=mean)
    m.Z.fix()
    qm = 0.5 * rng.normal(size=(num_inducing, d))
    Ls = np.zeros((d, num_inducing, num_inducing))
    for j in range(d):
        Ls[j] = np.tril(0.2 * rng.normal(size=(num_inducing, num_inducing)), -1)
        Ls[j][np.diag_indices(num_inducing)] = rng.uniform(0.5, 1.0, size=num_inducing)
    m.q_u_mean[:] = qm
    m.q_u_chol[:] = choleskies.triang_to_flat(Ls)

    cdir = os.path.join(outdir, name)
    os.makedirs(cdir, exist_ok=True)
    _write(os.path.join(cdir, "X.csv"), X)
    _write(os.path.join(cdir, "Y.csv"), Y)
    _write(os.path.join(cdir, "Xtest.csv"), Xs)
    _write(os.path.join(cdir, "Z.csv"), Z)
    _write(os.path.join(cdir, "q_u_mean.csv"), qm)
    _write(os.path.join(cdir, "q_u_chol.csv"), Ls.reshape(d * num_inducing, num_inducing),
           header="d stacked lower Cholesky factors, each M x M")
    _write(os.path.join(cdir, "mean_at_Z.csv"), mean.f(Z))

    batch = np.array([1, 4, 5, 9, 12, 17, 22, 28])
    _write(os.path.join(cdir, "batch.csv"), batch[None, :].astype(float))

    def dump(tag: str, rows):
        m.set_data(X[rows], Y[rows])
        m._trigger_params_changed()
        names = m.parameter_names_flat(include_fixed=True)
        p0 = m.param_array.copy()
        gpy_grad = m.gradient.copy()
        keep = [i for i, n in enumerate(names) if "inducing" not in n and "q_u" not in n]
        fd = {}
        for idx in keep:
            h = 1e-6 * (1.0 + abs(p0[idx]))
            m.param_array[idx] = p0[idx] + h
            m._trigger_params_changed()
            lp = np.asarray(m.log_likelihood()).item()
            m.param_array[idx] = p0[idx] - h
            m._trigger_params_changed()
            lm = np.asarray(m.log_likelihood()).item()
            m.param_array[idx] = p0[idx]
            m._trigger_params_changed()
            fd[idx] = (lp - lm) / (2 * h)
        with open(os.path.join(cdir, f"params_{tag}.csv"), "w") as f:
            f.write("name,value,gradient,gpy_reported_gradient\n")
            for i in keep:
                f.write(f"{names[i]},{p0[i]:.17g},{fd[i]:.17g},{gpy_grad[i]:.17g}\n")
        with open(os.path.join(cdir, f"loglik_{tag}.csv"), "w") as f:
            f.write(f"{np.asarray(m.log_likelihood()).item():.17g}\n")

    dump("full", np.arange(N))
    dump("batch", batch)
    mu, var = m.predict_noiseless(Xs)
    _write(os.path.join(cdir, "predict_noiseless.csv"), np.hstack([mu, var]),
           header="latent mean (D cols), latent variance (D cols)")


def _mapping_case(outdir: str, name: str, build, q: int, d: int, n: int = 15):
    """Forward values and gradients of a mapping for a fixed upstream gradient (no GP involved)."""
    rng = np.random.default_rng(SEED + zlib.crc32(name.encode()) % 100000)
    X = rng.uniform(-2.0, 2.0, size=(n, q))
    W = rng.normal(size=(n, d))  # dL/dF
    mapping = build(rng)
    mapping.update_gradients(W, X)
    cdir = os.path.join(outdir, name)
    os.makedirs(cdir, exist_ok=True)
    _write(os.path.join(cdir, "X.csv"), X)
    _write(os.path.join(cdir, "dLdF.csv"), W)
    _write(os.path.join(cdir, "F.csv"), mapping.f(X))
    _write(os.path.join(cdir, "gradX.csv"), mapping.gradients_X(W, X))
    if hasattr(mapping, "Z"):
        _write(os.path.join(cdir, "Z.csv"), mapping.Z)
    names = mapping.parameter_names_flat()
    with open(os.path.join(cdir, "params.csv"), "w") as f:
        f.write("name,value,gradient\n")
        for nm, v, g in zip(names, mapping.param_array, mapping.gradient):
            f.write(f"{nm},{v:.17g},{g:.17g}\n")
    return mapping


def _mapping_cases(outdir: str):
    def mlp(rng):
        m = mp.MLP(2, 2, hidden_dim=3)
        for p in (m.W1, m.b1, m.W2, m.b2):
            p[:] = rng.normal(size=p.shape)
        return m

    def kernel(rng):
        Z = rng.uniform(-2.0, 2.0, size=(4, 2))
        m = mp.Kernel(2, 2, Z, GPy.kern.RBF(2, variance=1.1, lengthscale=0.9))
        m.A[:] = rng.normal(size=m.A.shape)
        return m

    def piecewise(rng):
        # Unsorted breaks on purpose: parameter order is the order given.
        return mp.PiecewiseLinear(1, 1, values=[0.3, -0.8, 1.1, 0.2], breaks=[0.5, -1.2, 1.4, -0.1])

    def compound(rng):
        first = mp.MLP(2, 3, hidden_dim=2)
        for p in (first.W1, first.b1, first.W2, first.b2):
            p[:] = rng.normal(size=p.shape)
        second = mp.Linear(3, 2)
        second.A[:] = rng.normal(size=(3, 2))
        return mp.Compound(first, second)

    _mapping_case(outdir, "map_mlp_2d_2out", mlp, 2, 2)
    _mapping_case(outdir, "map_kernel_2d_2out", kernel, 2, 2)
    _mapping_case(outdir, "map_piecewise_1d", piecewise, 1, 1, n=25)
    _mapping_case(outdir, "map_compound_2d_2out", compound, 2, 2)


def main() -> int:
    outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join("testdata", "mean")
    os.makedirs(outdir, exist_ok=True)
    cases = [
        ("constant_1d", "constant", 1, 1),
        ("linear_1d", "linear", 1, 1),
        ("additive_1d", "additive", 1, 1),
        ("linear_2d_2out", "linear", 2, 2),
        ("additive_3d_2out", "additive", 3, 2),
    ]
    for name, kind, q, d in cases:
        _case(outdir, name, kind, q, d)

    _mapping_cases(outdir)
    _sparse_case(outdir, "sparse_linear_1d", "linear", 1, 1, 4)
    _sparse_case(outdir, "sparse_additive_2d_2out", "additive", 2, 2, 8)
    _svgp_case(outdir, "svgp_linear_1d", "linear", 1, 1, 4)
    _svgp_case(outdir, "svgp_additive_2d_2out", "additive", 2, 2, 6)

    commit = "unknown"
    try:
        commit = subprocess.check_output(
            ["git", "-C", os.path.dirname(os.path.dirname(GPy.__file__)), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        pass
    with open(os.path.join(outdir, "README.md"), "w") as f:
        f.write(
            "# GPy mean-function reference fixtures (CIP-0042 Phase 0)\n\n"
            "Generated by `scripts/gen_mean_fixtures.py`; do not edit by hand.\n\n"
            f"- GPy version: {GPy.__version__}\n"
            f"- GPy commit: {commit}\n"
            f"- numpy: {np.__version__}\n"
            f"- seed: {SEED}\n\n"
            "Per case directory: `X.csv`, `Y.csv`, `Xtest.csv`; for tag in `initial`, `optimised`:\n"
            "`params_<tag>.csv` (name, value, gradient in model space), `loglik_<tag>.csv`,\n"
            "`predict_<tag>.csv` (mean, variance incl. noise), `predict_noiseless_<tag>.csv`,\n"
            "`mean_at_test_<tag>.csv`. Parameter names are GPy's flat names. `initial` values are\n"
            "set by the generator and are exactly reproducible; `optimised` is a BFGS optimum and\n"
            "should be compared with a tolerance.\n"
        )
    print(f"wrote fixtures to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
