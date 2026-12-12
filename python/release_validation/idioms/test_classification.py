"""CIP-0060 idioms: GPClassification EP/Laplace and sparse EPDTC."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.release


def _toy_binary(n: int = 24, seed: int = 2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    Y = (X[:, :1] + 0.3 * rng.normal(size=(n, 1)) > 0).astype(float)
    return X, Y


def test_gp_classification_ep_predict():
    import gpc

    X, Y = _toy_binary()
    m = gpc.GPClassification(X, Y, inference="ep")
    assert np.isfinite(m.objective())
    mu, var = m.predict(X[:5])
    assert mu.shape[0] == 5 and np.isfinite(mu).all()


def test_gp_classification_laplace_predict():
    import gpc

    X, Y = _toy_binary(seed=3)
    m = gpc.GPClassification(X, Y, inference="laplace")
    assert np.isfinite(m.objective())
    mu, var = m.predict(X[:4])
    assert np.isfinite(mu).all() and np.isfinite(var).all()


def test_sparse_gp_classification_epdtc_objective():
    import gpc

    X, Y = _toy_binary(n=36, seed=4)
    Z = X[::6].copy()
    m = gpc.SparseGPClassification(X, Y, Z=Z, inference="ep")
    assert np.isfinite(m.objective())
