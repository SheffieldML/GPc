"""CIP-001D / CIP-0014: Python façade fix / unfix by path."""

from __future__ import annotations

import numpy as np
import pytest

import gpc


def _toy(n: int = 24, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = np.linspace(-1.5, 1.5, n)[:, None]
    Y = np.sin(2.0 * X) + 0.05 * rng.normal(size=X.shape)
    return X, Y


def test_gp_fix_drops_opt_param_and_unfix_restores():
    X, Y = _toy()
    m = gpc.models.GPRegression(X, Y, kernel="rbf")
    n0 = int(m.describe().opt_num_params)
    assert n0 >= 3
    assert m.is_fixed("rbf.variance") is False

    val = float(m.get_by_path("rbf.variance"))
    m.fix("rbf.variance")
    assert m.is_fixed("rbf.variance") is True
    assert int(m.describe().opt_num_params) == n0 - 1
    assert float(m.get_by_path("rbf.variance")) == pytest.approx(val)

    m.optimize(iters=5)
    assert float(m.get_by_path("rbf.variance")) == pytest.approx(val)

    m.unfix("kern.rbf.variance")
    assert m.is_fixed("rbf.variance") is False
    assert int(m.describe().opt_num_params) == n0


def test_sparse_fix_likelihood_variance():
    X, Y = _toy(seed=13)
    m = gpc.models.SparseGPRegression(
        X, Y, X[::4].copy(), kernel="rbf", approx="dtcvar"
    )
    n0 = int(m.opt_num_params())
    noise = float(m.get_by_path("likelihood.variance"))
    m.fix("likelihood.variance")
    assert m.is_fixed("likelihood.variance") is True
    assert int(m.opt_num_params()) == n0 - 1
    m.optimize(iters=5)
    assert float(m.get_by_path("likelihood.variance")) == pytest.approx(noise)
    m.unfix("likelihood.variance")
    assert int(m.opt_num_params()) == n0


def test_fix_unknown_path_raises():
    X, Y = _toy()
    m = gpc.models.GPRegression(X, Y, kernel="rbf")
    with pytest.raises(gpc.GpcError):
        m.fix("rbf.not_a_real_parameter")
