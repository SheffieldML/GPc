"""CIP-0052 tests: TPRegression, WarpedGP, InputWarpedGP and GPy 1.16.0rc2 parity."""

from __future__ import annotations

import numpy as np
import pytest

import gpc
from gpc.util import input_warping_functions as iwf
from gpc.util import warping_functions as wf


def _make_1d_data(n: int = 20, seed: int = 123):
    rng = np.random.default_rng(seed)
    X = np.linspace(-2.0, 2.0, n)[:, None]
    Y = np.sin(X) + 0.1 * rng.standard_normal((n, 1))
    return X, Y


def test_tp_regression_matches_gpy():
    GPy = pytest.importorskip("GPy")
    X, Y = _make_1d_data()

    k_gpc = gpc.kern.RBF(1, variance=1.3, lengthscale=0.9) + gpc.kern.White(1, variance=0.05)
    m_gpc = gpc.TPRegression(X, Y, kernel=k_gpc, deg_free=5.0)

    k_gpy = GPy.kern.RBF(1, variance=1.3, lengthscale=0.9) + GPy.kern.White(1, variance=0.05)
    m_gpy = GPy.models.TPRegression(X, Y, kernel=k_gpy, deg_free=5.0)

    assert np.isclose(
        m_gpc.log_likelihood(), float(np.asarray(m_gpy.log_likelihood()).item()), rtol=1e-6, atol=1e-6
    )

    Xnew = np.linspace(-2.5, 2.5, 8)[:, None]
    mu_c, var_c = m_gpc.predict(Xnew)
    mu_g, var_g = m_gpy.predict(Xnew)
    assert np.allclose(mu_c, mu_g, rtol=1e-5, atol=1e-5)
    assert np.allclose(var_c, var_g, rtol=1e-5, atol=1e-5)


def test_tp_regression_large_nu_approaches_gp():
    X, Y = _make_1d_data()
    k = gpc.kern.RBF(1, variance=1.0, lengthscale=1.0) + gpc.kern.White(1, variance=0.1)
    m_tp = gpc.TPRegression(X, Y, kernel=k, deg_free=1e5)
    m_gp = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1, variance=1.0, lengthscale=1.0))
    m_gp.set_by_path("Gaussian_noise.variance", 0.1)
    assert np.isclose(m_tp.log_likelihood(), -m_gp.objective(), rtol=1e-3, atol=1e-3)


def test_tp_regression_validation_and_optimize():
    X, Y = _make_1d_data()
    with pytest.raises(ValueError):
        gpc.TPRegression(X, Y, deg_free=0.0)
    m = gpc.TPRegression(X, Y, deg_free=4.0)
    ll0 = m.log_likelihood()
    m.optimize(max_iters=20)
    assert m.log_likelihood() >= ll0 - 1e-8


def test_warping_functions_roundtrip_and_gpy_parity():
    GPy = pytest.importorskip("GPy")
    y = np.linspace(0.2, 3.0, 12)[:, None]

    # TanhFunction parity
    psi = np.array([[0.4, 1.1, -0.5], [0.7, 0.8, 0.3]])
    d = 1.2
    w_c = wf.TanhFunction(n_terms=2, psi=psi, d=d)
    w_g = GPy.util.warping_functions.TanhFunction(n_terms=2)
    w_g.psi[:] = psi
    w_g.d[:] = d
    assert np.allclose(w_c.f(y), w_g.f(y), rtol=1e-10, atol=1e-10)
    assert np.allclose(w_c.fgrad_y(y), w_g.fgrad_y(y), rtol=1e-10, atol=1e-10)
    assert np.allclose(w_c.f_inv(w_c.f(y)), y, rtol=1e-10, atol=1e-10)

    # LogFunction parity
    l_c = wf.LogFunction()
    l_g = GPy.util.warping_functions.LogFunction()
    assert np.allclose(l_c.f(y), l_g.f(y), rtol=1e-12, atol=1e-12)
    assert np.allclose(l_c.fgrad_y(y), l_g.fgrad_y(y), rtol=1e-12, atol=1e-12)
    assert np.allclose(l_c.f_inv(l_c.f(y)), y, rtol=1e-12, atol=1e-12)


def test_warped_gp_matches_gpy_and_predicts():
    GPy = pytest.importorskip("GPy")
    X, Y_raw = _make_1d_data()
    Y = np.exp(0.5 * Y_raw)  # strictly positive for LogFunction

    m_c = gpc.WarpedGP(
        X, Y, kernel=gpc.kern.RBF(1, variance=1.0, lengthscale=1.0), warping_function=wf.LogFunction()
    )
    m_g = GPy.models.WarpedGP(
        X, Y, kernel=GPy.kern.RBF(1, variance=1.0, lengthscale=1.0), warping_function=GPy.util.warping_functions.LogFunction()
    )
    m_g.Gaussian_noise.variance = 1.0

    assert np.isclose(
        m_c.log_likelihood(), float(np.asarray(m_g.log_likelihood()).item()), rtol=1e-5, atol=1e-5
    )

    m_tanh = gpc.WarpedGP(X, Y_raw, warping_terms=2)
    m_tanh.optimize(max_iters=15)
    mu, var = m_tanh.predict(X[:5])
    assert mu.shape == (5, 1) and var.shape == (5, 1)
    assert np.all(np.isfinite(mu)) and np.all(var >= 0.0)


def test_kumar_warping_and_input_warped_gp_parity():
    GPy = pytest.importorskip("GPy")
    X, Y = _make_1d_data()
    params = np.array([[1.4, 0.8]])

    kw_c = iwf.KumarWarping(X, warping_indices=[0], params=params)
    kw_g = GPy.util.input_warping_functions.KumarWarping(X, warping_indices=[0])
    kw_g.params[:] = params

    assert np.allclose(kw_c.f(X, test_data=False), kw_g.f(X, test_data=False), rtol=1e-10, atol=1e-10)
    Xnew = np.linspace(-1.5, 1.5, 6)[:, None]
    assert np.allclose(kw_c.f(Xnew, test_data=True), kw_g.f(Xnew, test_data=True), rtol=1e-10, atol=1e-10)

    m_c = gpc.InputWarpedGP(X, Y, kernel=gpc.kern.RBF(1), warping_function=kw_c)
    ll0 = m_c.log_likelihood()
    assert np.isfinite(ll0)
    m_c.optimize(max_iters=15)
    mu, var = m_c.predict(Xnew)
    assert mu.shape == (6, 1) and var.shape == (6, 1)
    assert np.all(np.isfinite(mu)) and np.all(var >= 0.0)
