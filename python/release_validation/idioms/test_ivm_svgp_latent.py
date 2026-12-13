"""CIP-0060 idioms: IVM, SVGP, SVI BGPLVM smokes."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.release


def test_ivm_active_set_smoke():
    import gpc

    rng = np.random.default_rng(5)
    X = rng.normal(size=(30, 2))
    Y = (X[:, :1] > 0).astype(float)
    m = gpc.IVM(X, Y, kernel="rbf", num_active=8)
    m.optimize(kern_iters=5, noise_iters=5)
    proba = m.predict_proba(X[:3])
    assert proba.shape == (3, 1)
    assert np.isfinite(proba).all()


def test_svgp_hensman_elbo():
    import gpc

    X = np.linspace(0, 2, 12)[:, None]
    Y = np.sin(X)
    Z = X[:4].copy()
    m = gpc.SVGP(X, Y, Z, kernel="rbf", beta=50.0)
    assert np.isfinite(m.elbo())
    assert np.isfinite(m.objective())


def test_svi_bayesian_gplvm_elbo():
    import gpc

    rng = np.random.default_rng(7)
    Y = rng.normal(size=(12, 3))
    m = gpc.SviBayesianGPLVM(Y, input_dim=2, num_inducing=4)
    assert np.isfinite(m.elbo())
    assert m.objective() == pytest.approx(-m.elbo())
