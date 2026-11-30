"""CIP-004A Phase 6: GPy 1.16.0rc2 parity for ODE_UY, ODE_UYC, ODE_st, and ODE_t."""

import numpy as np
import pytest

import gpc


def _gpy():
    return pytest.importorskip("GPy")


def test_ode_uy_matches_gpy_values_and_gradients():
    GPy = _gpy()
    X = np.array([[0.2, 0.0], [1.3, 0.0], [0.7, 1.0], [2.1, 1.0]])
    X2 = np.array([[0.5, 0.0], [1.8, 1.0], [0.1, 1.0]])

    ref = GPy.kern.ODE_UY(2, variance_U=2.5, variance_Y=1.2, lengthscale_U=1.4, lengthscale_Y=0.8)
    # GPy ODE_UY.__init__ has a typo assigning variance_Y->variance_U and lengthscale_Y->lengthscale_U.
    ref.variance_U = 2.5
    ref.lengthscale_U = 1.4
    got = gpc.kern.ODE_UY(2, variance_U=2.5, variance_Y=1.2, lengthscale_U=1.4, lengthscale_Y=0.8)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(401)
    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    ref_grad = np.array([
        float(np.asarray(ref.variance_Y.gradient).ravel()[0]),
        float(np.asarray(ref.variance_U.gradient).ravel()[0]),
        float(np.asarray(ref.lengthscale_Y.gradient).ravel()[0]),
        float(np.asarray(ref.lengthscale_U.gradient).ravel()[0]),
    ])
    np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-6, atol=1e-6)


def test_ode_uyc_matches_gpy_values_and_gradients():
    GPy = _gpy()
    X = np.array([[0.2, 0.0], [1.3, 0.0], [0.7, 1.0], [2.1, 1.0]])
    X2 = np.array([[0.5, 0.0], [1.8, 1.0], [0.1, 1.0]])

    ref = GPy.kern.ODE_UYC(2, variance_U=2.5, variance_Y=1.2, lengthscale_U=1.4, lengthscale_Y=0.8, ubias=0.6)
    got = gpc.kern.ODE_UYC(2, variance_U=2.5, variance_Y=1.2, lengthscale_U=1.4, lengthscale_Y=0.8, ubias=0.6)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(402)
    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    ref_grad = np.array([
        float(np.asarray(ref.variance_Y.gradient).ravel()[0]),
        float(np.asarray(ref.variance_U.gradient).ravel()[0]),
        float(np.asarray(ref.lengthscale_Y.gradient).ravel()[0]),
        float(np.asarray(ref.lengthscale_U.gradient).ravel()[0]),
        float(np.asarray(ref.ubias.gradient).ravel()[0]),
    ])
    np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-6, atol=1e-6)


def test_ode_st_matches_gpy_values_and_gradients():
    GPy = _gpy()
    X = np.array([
        [0.2, 0.5, 0.0],
        [1.3, -0.4, 0.0],
        [0.7, 0.9, 1.0],
        [2.1, 0.1, 1.0],
    ])
    X2 = np.array([
        [0.4, 0.2, 0.0],
        [1.5, -0.1, 1.0],
        [0.9, 0.6, 1.0],
    ])
    kw = dict(a=0.9, b=1.3, c=0.7, variance_Yx=2.4, variance_Yt=1.6, lengthscale_Yx=1.8, lengthscale_Yt=1.1)
    ref = GPy.kern.ODE_st(3, **kw)
    got = gpc.kern.ODE_st(3, **kw)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(403)
    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    ref_grad = np.array([
        float(np.asarray(ref.a.gradient).ravel()[0]),
        float(np.asarray(ref.b.gradient).ravel()[0]),
        float(np.asarray(ref.c.gradient).ravel()[0]),
        float(np.asarray(ref.variance_Yt.gradient).ravel()[0]),
        float(np.asarray(ref.variance_Yx.gradient).ravel()[0]),
        float(np.asarray(ref.lengthscale_Yt.gradient).ravel()[0]),
        float(np.asarray(ref.lengthscale_Yx.gradient).ravel()[0]),
    ])
    np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-10, atol=1e-10)


def test_ode_t_matches_gpy_values_and_gradients():
    GPy = _gpy()
    X = np.array([[0.2, 0.0], [1.3, 0.0], [0.7, 1.0], [2.1, 1.0]])
    X2 = np.array([[0.5, 0.0], [1.8, 1.0], [0.1, 1.0]])
    kw = dict(a=1.0, c=1.0, variance_Yt=2.2, lengthscale_Yt=1.3, ubias=0.8)
    ref = GPy.kern.ODE_t(2, **kw)
    got = gpc.kern.ODE_t(2, **kw)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(404)
    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    ref_grad = np.array([
        0.0,
        0.0,
        float(np.asarray(ref.variance_Yt.gradient).ravel()[0]),
        float(np.asarray(ref.lengthscale_Yt.gradient).ravel()[0]),
        float(np.asarray(ref.ubias.gradient).ravel()[0]),
    ])
    np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-10, atol=1e-10)


def test_phase6_exports_and_validation():
    for name in ("ODE_UY", "ODE_UYC", "ODE_st", "ODE_t"):
        assert name in gpc.kern.__all__
        assert hasattr(gpc.kern, name)
    with pytest.raises(ValueError):
        gpc.kern.ODE_UY(3)
    with pytest.raises(ValueError):
        gpc.kern.ODE_UYC(1)
    with pytest.raises(ValueError):
        gpc.kern.ODE_st(2)
    with pytest.raises(ValueError):
        gpc.kern.ODE_t(3)
