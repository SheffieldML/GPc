"""CIP-004A Phase 5: GPy 1.16.0rc2 parity for integral, derivative, and multi-output kernels.

Phase 5a covers Integral, Integral_Limits, and Multidimensional_Integral_Limits.
"""

import numpy as np
import pytest

import gpc


def _gpy():
    return pytest.importorskip("GPy")


# ---------------------------------------------------------------- Phase 5a: Integral*


def test_integral_matches_gpy_values_and_gradients():
    GPy = _gpy()
    X = np.array([[0.3], [1.1], [2.4], [0.7]])
    X2 = np.array([[0.2], [1.5], [2.0]])
    ref = GPy.kern.Integral(1, variances=1.4, lengthscale=0.9)
    got = gpc.kern.Integral(1, variances=1.4, lengthscale=0.9)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(301)
    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    ref_grad = np.array([
        float(np.asarray(ref.variances.gradient).ravel()[0]),
        float(np.asarray(ref.lengthscale.gradient).ravel()[0]),
    ])
    np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-10, atol=1e-12)


def test_integral_limits_matches_gpy_values_and_gradients():
    GPy = _gpy()
    # Columns: [t (upper), s (lower)]
    X = np.array([[1.0, 0.2], [2.1, 0.8], [3.0, 1.5], [1.6, 0.5]])
    X2 = np.array([[0.6, 0.0], [1.8, 0.0], [2.5, 0.0]])
    ref = GPy.kern.Integral_Limits(2, variances=1.3, lengthscale=1.1)
    got = gpc.kern.Integral_Limits(2, variances=1.3, lengthscale=1.1)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(302)
    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    ref_grad = np.array([
        float(np.asarray(ref.variances.gradient).ravel()[0]),
        float(np.asarray(ref.lengthscale.gradient).ravel()[0]),
    ])
    np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-10, atol=1e-12)


def test_multidim_integral_limits_matches_gpy_values_and_gradients():
    GPy = _gpy()
    # 2D bins: [t0, s0, t1, s1]
    X = np.array([
        [1.0, 0.1, 0.9, 0.0],
        [2.0, 0.7, 1.8, 0.4],
        [2.8, 1.2, 2.5, 1.0],
        [1.5, 0.3, 1.3, 0.2],
    ])
    X2 = np.array([
        [0.5, 0.0, 0.5, 0.0],
        [1.6, 0.0, 1.2, 0.0],
        [2.2, 0.0, 2.0, 0.0],
    ])
    ls = np.array([0.8, 1.4])
    ref = GPy.kern.Multidimensional_Integral_Limits(4, variances=1.2, lengthscale=ls.copy())
    got = gpc.kern.Multidimensional_Integral_Limits(4, variances=1.2, lengthscale=ls)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(303)
    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    ref_grad = np.concatenate([
        np.asarray(ref.variances.gradient, dtype=float).ravel(),
        np.asarray(ref.lengthscale.gradient, dtype=float).ravel(),
    ])
    np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-10, atol=1e-12)


def test_integral_validation_and_export():
    for name in ("Integral", "Integral_Limits", "Multidimensional_Integral_Limits"):
        assert name in gpc.kern.__all__
        assert hasattr(gpc.kern, name)
    with pytest.raises(ValueError):
        gpc.kern.Integral(0)
    with pytest.raises(ValueError):
        gpc.kern.Integral_Limits(1)
    with pytest.raises(ValueError):
        gpc.kern.Multidimensional_Integral_Limits(3)
