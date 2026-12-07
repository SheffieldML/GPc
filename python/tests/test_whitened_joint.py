"""CIP-0057: whitened joint HMC from Python."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

import gpc


def _classify(n=6):
    X = np.linspace(0.0, 1.0, n)[:, None]
    Y = (X[:, 0] > 0.5).astype(float)[:, None]
    m = gpc.models.GPClassification(X, Y, kernel=gpc.kern.RBF(1), inference="laplace")
    gpc.inference.set_prior(m, "rbf.lengthscale", "gamma", 2.0, 1.0)
    gpc.inference.set_prior(m, "rbf.variance", "gamma", 2.0, 1.0)
    return m


def test_dense_probit_joint_samples_and_csv():
    m = _classify()
    res = gpc.inference.whitened_joint_hmc(
        m, num_samples=30, burn_in=20, seed=5, step_size=0.05, num_leapfrog=4
    )
    assert res.eta.shape == (30, 6)
    assert res.f.shape == (30, 6)
    assert res.theta is not None and res.theta.shape[0] == 30
    assert res.log_posterior.shape == (30,)
    assert res.names_eta == [f"eta[{i}]" for i in range(6)]
    assert res.names_f == [f"f[{i}]" for i in range(6)]
    assert np.all(np.isfinite(res.eta))
    assert np.all(np.isfinite(res.f))
    assert np.all(np.isfinite(res.log_posterior))
    assert 0.0 <= res.accept_rate <= 1.0
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        res.to_csv(path)
        text = open(path).readline()
        assert text.startswith("iteration,log_posterior,eta[0]")
        assert "f[0]" in text
    finally:
        os.remove(path)


def test_same_seed_reproduces():
    a = gpc.inference.whitened_joint_hmc(
        _classify(), num_samples=8, burn_in=5, seed=11, step_size=0.05, num_leapfrog=3
    )
    b = gpc.inference.whitened_joint_hmc(
        _classify(), num_samples=8, burn_in=5, seed=11, step_size=0.05, num_leapfrog=3
    )
    assert np.array_equal(a.eta, b.eta)
    assert np.array_equal(a.f, b.f)


def test_improper_refused_without_priors():
    X = np.linspace(0.0, 1.0, 5)[:, None]
    Y = (X[:, 0] > 0.5).astype(float)[:, None]
    m = gpc.models.GPClassification(X, Y, kernel=gpc.kern.RBF(1), inference="laplace")
    with pytest.raises(gpc.GpcError, match="improper"):
        gpc.inference.whitened_joint_hmc(m, num_samples=2, burn_in=0)


def test_sparse_is_refused():
    X = np.linspace(0.0, 1.0, 6)[:, None]
    Y = np.sin(X)
    Z = X[:2].copy()
    sparse = gpc.models.SparseGPRegression(X, Y, Z)
    with pytest.raises(gpc.GpcError, match="FTC"):
        gpc.inference.whitened_joint_hmc(sparse, num_samples=2, burn_in=0)


def test_csvgp_and_deepgp_have_no_method():
    X = np.linspace(0.0, 1.0, 6)[:, None]
    Y = np.sin(X)
    Z = X[:2].copy()
    csvgp = gpc.models.CSvgp(X, Y, Z)
    deep = gpc.models.DeepGP(X, Y, num_inducing=2, layers=2)
    for model in (csvgp, deep):
        with pytest.raises(TypeError, match="whitened joint HMC"):
            gpc.inference.whitened_joint_hmc(model, num_samples=2, burn_in=0)
