"""CIP-0060 idioms: StateSpace + sde kernel smoke."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.release


def test_statespace_matern32_objective_predict():
    import gpc

    X = np.linspace(0.0, 5.0, 25)[:, None]
    Y = np.sin(X) + 0.05 * np.random.default_rng(8).normal(size=X.shape)
    m = gpc.StateSpace(X, Y, kernel=gpc.kern.sde_Matern32(1))
    assert np.isfinite(m.objective())
    mu, var = m.predict(X[:5])
    assert mu.shape[0] == 5 and np.isfinite(mu).all()
