"""CIP-0044 Phase 5: INLA façade over Laplace GPClassification."""

from __future__ import annotations

import numpy as np
import pytest

import gpc


def _bernoulli(n=25, seed=1):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(-3, 3, (n, 1)), axis=0)
    Y = (rng.uniform(size=(n, 1)) < 1 / (1 + np.exp(-3 * np.sin(1.5 * X)))).astype(float)
    return X, Y


def _laplace_model():
    X, Y = _bernoulli()
    m = gpc.models.GPClassification(X, Y, inference="laplace", verbosity=0)
    gpc.inference.set_prior(m, "rbf.lengthscale", "gamma", 2.0, 1.0)
    gpc.inference.set_prior(m, "rbf.variance", "gamma", 2.0, 1.0)
    return m, X


def test_inla_requires_laplace():
    X, Y = _bernoulli()
    m = gpc.models.GPClassification(X, Y, inference="ep", verbosity=0)
    gpc.inference.set_prior(m, "rbf.lengthscale", "gamma", 2.0, 1.0)
    gpc.inference.set_prior(m, "rbf.variance", "gamma", 2.0, 1.0)
    with pytest.raises(gpc.GpcError, match="Laplace"):
        gpc.inference.inla(m, X, design="grid")


def test_inla_grid_shapes_and_weights():
    m, X = _laplace_model()
    res = gpc.inference.inla(m, X, design="grid", seed=0)
    assert res.design == "grid"
    assert res.mean.shape == (X.shape[0], 1)
    assert res.variance.shape == res.mean.shape
    assert res.num_points >= 1
    assert res.num_hyperparameters == 2
    assert np.all(np.isfinite(res.mean))
    assert np.all(res.variance >= 0.0)
    assert abs(res.weights.sum() - 1.0) < 1e-9
    assert res.effective_sample_size >= 1.0
    assert res.mode.shape == (2,)


def test_inla_increases_predictive_variance_vs_map():
    m, X = _laplace_model()
    m.optimize(iters=50)
    mu_map, var_map = m.predict_noiseless(X)
    res = gpc.inference.inla(m, X, design="grid", optimise=False, seed=0)
    # Away from data the mixture variance should not be smaller than MAP.
    assert float(np.mean(res.variance)) >= float(np.mean(var_map)) - 1e-6
    assert np.all(np.isfinite(res.mean))


def test_inla_restores_starting_params_when_not_optimising():
    m, X = _laplace_model()
    before = {p: m.get_by_path(p) for p in m.param_paths()}
    gpc.inference.inla(m, X, design="ccd", optimise=False, seed=1)
    after = {p: m.get_by_path(p) for p in m.param_paths()}
    for path, val in before.items():
        assert after[path] == pytest.approx(val, rel=0, abs=1e-8)
