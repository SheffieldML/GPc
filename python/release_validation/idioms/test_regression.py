"""CIP-0060 idioms: GPRegression / SparseGPRegression."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.release


def test_gp_regression_optimize_predict():
    import gpc

    rng = np.random.default_rng(0)
    X = np.linspace(0.0, 1.0, 20)[:, None]
    Y = np.sin(2.0 * np.pi * X) + 0.05 * rng.normal(size=X.shape)
    m = gpc.GPRegression(X, Y)
    m.optimize(iters=15)
    mu, var = m.predict(X)
    assert mu.shape == Y.shape and var.shape == Y.shape
    assert np.isfinite(mu).all() and np.isfinite(var).all()
    assert np.isfinite(m.objective())


def test_sparse_gp_regression_objective_predict():
    import gpc

    rng = np.random.default_rng(1)
    X = np.linspace(-1.0, 1.0, 40)[:, None]
    Y = np.cos(np.pi * X) + 0.08 * rng.normal(size=X.shape)
    Z = np.linspace(-1.0, 1.0, 8)[:, None]
    m = gpc.SparseGPRegression(X, Y, Z=Z)
    ll = m.objective()
    assert np.isfinite(ll)
    mu, var = m.predict(X[:5])
    assert mu.shape == (5, 1) and np.isfinite(mu).all()
