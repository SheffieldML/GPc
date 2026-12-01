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


# ---------------------------------------------------------------- Phase 5b: DiffKern


def test_diff_kern_matches_gpy_values_and_gradients():
    GPy = _gpy()
    rng = np.random.default_rng(310)
    X = rng.normal(size=(6, 2))
    X2 = rng.normal(size=(4, 2))
    base_ref = GPy.kern.RBF(2, variance=1.5, lengthscale=0.8)
    ref = GPy.kern.DiffKern(base_ref, 0)
    base_got = gpc.kern.RBF(2, variance=1.5, lengthscale=0.8)
    got = gpc.kern.DiffKern(base_got, 0)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-6, atol=1e-6)

    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    # GPc RBF params are [inverseWidth, variance]; convert GPy [variance, lengthscale]
    inv_w_grad = -0.5 * (0.8 ** 3) * float(np.asarray(base_ref.lengthscale.gradient).ravel()[0])
    var_grad = float(np.asarray(base_ref.variance.gradient).ravel()[0])
    np.testing.assert_allclose(got_grad, np.array([inv_w_grad, var_grad]), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------- Phase 5c: Multi-output combinators


def test_independent_outputs_single_and_list_matches_gpy():
    GPy = _gpy()
    rng = np.random.default_rng(320)
    X_feat = rng.normal(size=(8, 2))
    idx = np.array([0, 1, 0, 1, 0, 1, 1, 0], dtype=float)[:, None]
    X = np.hstack([X_feat, idx])
    X2_feat = rng.normal(size=(5, 2))
    idx2 = np.array([1, 0, 1, 0, 0], dtype=float)[:, None]
    X2 = np.hstack([X2_feat, idx2])

    # Single shared kernel
    ref_s = GPy.kern.IndependentOutputs(GPy.kern.RBF(2, variance=1.3, lengthscale=0.9))
    got_s = gpc.kern.IndependentOutputs(gpc.kern.RBF(2, variance=1.3, lengthscale=0.9))
    np.testing.assert_allclose(np.asarray(got_s.K(X)), ref_s.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got_s.K(X, X2)), ref_s.K(X, X2), rtol=1e-12, atol=1e-12)

    # Per-output kernel list
    ref_l = GPy.kern.IndependentOutputs([
        GPy.kern.RBF(2, variance=1.2, lengthscale=0.7),
        GPy.kern.RBF(2, variance=0.8, lengthscale=1.4),
    ])
    got_l = gpc.kern.IndependentOutputs([
        gpc.kern.RBF(2, variance=1.2, lengthscale=0.7),
        gpc.kern.RBF(2, variance=0.8, lengthscale=1.4),
    ])
    np.testing.assert_allclose(np.asarray(got_l.K(X)), ref_l.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got_l.K(X, X2)), ref_l.K(X, X2), rtol=1e-12, atol=1e-12)

    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref_l.update_gradients_full(cov, X)
    got_grad = np.asarray(got_l._grad_params(X, cov)).ravel()
    k0, k1 = ref_l.kern
    ref_grad = np.array([
        -0.5 * (0.7 ** 3) * float(np.asarray(k0.lengthscale.gradient).ravel()[0]),
        float(np.asarray(k0.variance.gradient).ravel()[0]),
        -0.5 * (1.4 ** 3) * float(np.asarray(k1.lengthscale.gradient).ravel()[0]),
        float(np.asarray(k1.variance.gradient).ravel()[0]),
    ])
    np.testing.assert_allclose(got_grad, ref_grad, rtol=1e-10, atol=1e-12)


def test_hierarchical_matches_gpy_values_and_gradients():
    GPy = _gpy()
    rng = np.random.default_rng(321)
    t = rng.normal(size=(8, 1))
    lvl1 = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)[:, None]
    lvl2 = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=float)[:, None]
    X = np.hstack([t, lvl1, lvl2])
    X2 = np.hstack([rng.normal(size=(4, 1)), np.array([[0], [0], [1], [1]], dtype=float), np.array([[0], [1], [2], [3]], dtype=float)])

    ref = GPy.kern.Hierarchical([
        GPy.kern.RBF(1, variance=1.4, lengthscale=1.2),
        GPy.kern.RBF(1, variance=0.7, lengthscale=0.8),
        GPy.kern.RBF(1, variance=0.3, lengthscale=0.5),
    ])
    got = gpc.kern.Hierarchical([
        gpc.kern.RBF(1, variance=1.4, lengthscale=1.2),
        gpc.kern.RBF(1, variance=0.7, lengthscale=0.8),
        gpc.kern.RBF(1, variance=0.3, lengthscale=0.5),
    ])
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)

    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    cov = 0.5 * (cov + cov.T)
    # Fresh GPy instance because GPy's Hierarchical.K mutates parts[0].K's cache in place.
    ref_g = GPy.kern.Hierarchical([
        GPy.kern.RBF(1, variance=1.4, lengthscale=1.2),
        GPy.kern.RBF(1, variance=0.7, lengthscale=0.8),
        GPy.kern.RBF(1, variance=0.3, lengthscale=0.5),
    ])
    ref_g.update_gradients_full(cov, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    ls_vals = [1.2, 0.8, 0.5]
    ref_grad = []
    for k, ls in zip(ref_g.parts, ls_vals):
        ref_grad.append(-0.5 * (ls ** 3) * float(np.asarray(k.lengthscale.gradient).ravel()[0]))
        ref_grad.append(float(np.asarray(k.variance.gradient).ravel()[0]))
    np.testing.assert_allclose(got_grad, np.array(ref_grad), rtol=1e-10, atol=1e-12)


def test_multioutput_kern_matches_gpy():
    GPy = _gpy()
    rng = np.random.default_rng(322)
    X = np.hstack([rng.normal(size=(6, 1)), np.array([0, 0, 0, 1, 1, 1], dtype=float)[:, None]])
    X2 = np.hstack([rng.normal(size=(4, 1)), np.array([0, 1, 0, 1], dtype=float)[:, None]])

    ref = GPy.kern.MultioutputKern([
        GPy.kern.RBF(1, variance=1.2, lengthscale=0.9),
        GPy.kern.RBF(1, variance=0.7, lengthscale=1.3),
    ])
    got = gpc.kern.MultioutputKern([
        gpc.kern.RBF(1, variance=1.2, lengthscale=0.9),
        gpc.kern.RBF(1, variance=0.7, lengthscale=1.3),
    ])
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)


def test_multioutput_derivative_kern_matches_gpy_values_and_gradients():
    GPy = _gpy()
    rng = np.random.default_rng(323)
    X_feat = rng.normal(size=(9, 2))
    idx = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=float)[:, None]
    X = np.hstack([X_feat, idx])
    X2_feat = rng.normal(size=(6, 2))
    idx2 = np.array([0, 1, 2, 0, 1, 2], dtype=float)[:, None]
    X2 = np.hstack([X2_feat, idx2])

    k_ref = GPy.kern.RBF(2, variance=1.4, lengthscale=0.9)
    ref = GPy.kern.MultioutputDerivativeKern([
        k_ref,
        GPy.kern.DiffKern(k_ref, 0),
        GPy.kern.DiffKern(k_ref, 1),
    ])
    k_got = gpc.kern.RBF(2, variance=1.4, lengthscale=0.9)
    got = gpc.kern.MultioutputDerivativeKern([
        k_got,
        gpc.kern.DiffKern(k_got, 0),
        gpc.kern.DiffKern(k_got, 1),
    ])

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-6, atol=1e-6)

    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X)
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    inv_w_grad = -0.5 * (0.9 ** 3) * float(np.asarray(k_ref.lengthscale.gradient).ravel()[0])
    var_grad = float(np.asarray(k_ref.variance.gradient).ravel()[0])
    np.testing.assert_allclose(got_grad, np.array([inv_w_grad, var_grad]), rtol=1e-5, atol=1e-5)


def test_phase5_exports():
    for name in (
        "DiffKern",
        "IndependentOutputs",
        "Hierarchical",
        "MultioutputKern",
        "MultioutputDerivativeKern",
    ):
        assert name in gpc.kern.__all__
        assert hasattr(gpc.kern, name)
