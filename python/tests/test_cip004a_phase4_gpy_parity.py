"""CIP-004A Phase 4: GPy 1.16.0rc2 parity for symmetry, grid, and split/branching kernels.

Covers Phase 4a (Symmetric), 4b (GridRBF), 4c (SplitKern), and 4d (DEtime / DiffGenomeKern).
"""

import numpy as np
import pytest

import gpc


def _gpy():
    return pytest.importorskip("GPy")


def _inputs(n, d, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d))


# ---------------------------------------------------------------- Symmetric (Phase 4a)


@pytest.mark.parametrize("symmetry_type", ["even", "odd"])
def test_symmetric_matches_gpy_values_and_gradients_rbf(symmetry_type):
    GPy = _gpy()
    X = _inputs(7, 2, 201)
    X2 = _inputs(5, 2, 202)
    # Reflection across x_0 = 0
    T = np.array([[-1.0, 0.0], [0.0, 1.0]])

    ref_base = GPy.kern.RBF(2, variance=1.4, lengthscale=0.8)
    ref = GPy.kern.Symmetric(ref_base, T, symmetry_type=symmetry_type)

    got_base = gpc.kern.RBF(2, variance=1.4, lengthscale=0.8)
    got = gpc.kern.Symmetric(got_base, T, symmetry_type=symmetry_type)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X, None), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(203)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    # CRbfKern parameter order: inverseWidth (= 1/l^2), variance; match against base_kernel FD or mapped grad.
    # Use Linear(1, variances) or compare via finite differences on got.K as well:
    ref_dvar = float(np.asarray(ref_base.variance.gradient).ravel()[0])
    ref_dl = float(np.asarray(ref_base.lengthscale.gradient).ravel()[0])
    # d/d(invWidth) = d/dl * dl/d(invWidth) = d/dl * (-0.5 * l^3)
    l = 0.8
    ref_gpc_order = np.array([ref_dl * (-0.5 * l**3), ref_dvar])
    np.testing.assert_allclose(got_grad, ref_gpc_order, rtol=1e-10, atol=1e-12)

    cov_self = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov_self, X, None)
    got_grad_self = np.asarray(got._grad_params(X, cov_self)).ravel()
    ref_gpc_self = np.array(
        [
            float(np.asarray(ref_base.lengthscale.gradient).ravel()[0]) * (-0.5 * l**3),
            float(np.asarray(ref_base.variance.gradient).ravel()[0]),
        ]
    )
    np.testing.assert_allclose(got_grad_self, ref_gpc_self, rtol=1e-10, atol=1e-12)


def test_symmetric_non_symmetric_transform_matches_gpy():
    """90-degree rotation matrix (A != A^T) checks transpose handling in X_sym = X @ A."""
    GPy = _gpy()
    X = _inputs(6, 2, 211)
    X2 = _inputs(4, 2, 212)
    T = np.array([[0.0, -1.0], [1.0, 0.0]])
    ref = GPy.kern.Symmetric(GPy.kern.Matern32(2, variance=1.2, lengthscale=1.1), T, symmetry_type="even")
    got = gpc.kern.Symmetric(gpc.kern.Matern32(2, variance=1.2, lengthscale=1.1), T, symmetry_type="even")
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)


def test_symmetric_compound_base_kernel_matches_gpy():
    GPy = _gpy()
    X = _inputs(5, 2, 221)
    T = np.array([[-1.0, 0.0], [0.0, -1.0]])
    ref = GPy.kern.Symmetric(
        GPy.kern.RBF(2, variance=0.7, lengthscale=1.3) + GPy.kern.Linear(2, variances=0.4),
        T,
        symmetry_type="odd",
    )
    got = gpc.kern.Symmetric(
        gpc.kern.RBF(2, variance=0.7, lengthscale=1.3) + gpc.kern.Linear(2, variance=0.4),
        T,
        symmetry_type="odd",
    )
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X, None), rtol=1e-12, atol=1e-12)


def test_symmetric_validation_and_export():
    assert "Symmetric" in gpc.kern.__all__
    assert hasattr(gpc.kern, "Symmetric")
    with pytest.raises(TypeError):
        gpc.kern.Symmetric("not a kernel", np.eye(2))
    with pytest.raises(ValueError):
        gpc.kern.Symmetric(gpc.kern.RBF(2), np.eye(2), symmetry_type="invalid")
    with pytest.raises(ValueError):
        gpc.kern.Symmetric(gpc.kern.RBF(2), np.ones((2, 3)))


# ---------------------------------------------------------------- GridRBF (Phase 4b)


@pytest.mark.parametrize("ard,orig_dims", [(False, 1), (False, 3), (True, 2)])
def test_gridrbf_matches_gpy_values_and_lengthscale_gradients(ard, orig_dims):
    GPy = _gpy()
    X = _inputs(6, 2, 231)
    X2 = _inputs(4, 2, 232)
    ls = np.array([0.8, 1.5]) if ard else 1.2
    ref = GPy.kern.GridRBF(2, variance=2.1, lengthscale=ls, ARD=ard, originalDimensions=orig_dims)
    got = gpc.kern.GridRBF(2, variance=2.1, lengthscale=ls, ARD=ard, originalDimensions=orig_dims)
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    # GPy's GridRBF inherits Stationary.Kdiag (returns variance instead of variance**(1/D)),
    # so compare against np.diag(ref.K(X)).
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), np.diag(ref.K(X)), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(233)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    # Lengthscale gradients match GPy directly; variance gradient in gpc uses the exact
    # (1 / originalDimensions) chain-rule factor (GPy inherits Stationary's K/variance without 1/D).
    np.testing.assert_allclose(got_grad[1:], np.asarray(ref.lengthscale.gradient).ravel(), rtol=1e-10, atol=1e-12)
    eps = 1e-6
    Kp = np.asarray(gpc.kern.GridRBF(2, variance=2.1 + eps, lengthscale=ls, ARD=ard, originalDimensions=orig_dims).K(X, X2))
    Km = np.asarray(gpc.kern.GridRBF(2, variance=2.1 - eps, lengthscale=ls, ARD=ard, originalDimensions=orig_dims).K(X, X2))
    fd_var = np.sum(cov * (Kp - Km)) / (2.0 * eps)
    np.testing.assert_allclose(got_grad[0], fd_var, rtol=1e-6, atol=1e-8)


def test_gridrbf_validation_and_export():
    assert "GridRBF" in gpc.kern.__all__
    with pytest.raises(ValueError):
        gpc.kern.GridRBF(0)
    with pytest.raises(ValueError):
        gpc.kern.GridRBF(2, originalDimensions=0)


# ---------------------------------------------------------------- SplitKern (Phase 4c)


def test_split_kern_matches_gpy_values_and_gradients():
    GPy = _gpy()
    X = np.array([[0.1, 0.0], [0.4, 0.0], [0.8, 0.0], [0.2, 1.0], [0.6, 1.0], [1.1, 1.0]])
    X2 = np.array([[0.15, 0.0], [0.9, 0.0], [0.35, 1.0], [1.2, 1.0]])
    Xp = np.array([[0.5]])

    ref_base = GPy.kern.RBF(1, variance=1.2, lengthscale=0.75)
    ref = GPy.kern.SplitKern(ref_base, Xp, index_dim=-1)
    got = gpc.kern.SplitKern(gpc.kern.RBF(1, variance=1.2, lengthscale=0.75), Xp, index_dim=-1)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(241)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    l = 0.75
    ref_gpc = np.array([
        float(np.asarray(ref_base.lengthscale.gradient).ravel()[0]) * (-0.5 * l**3),
        float(np.asarray(ref_base.variance.gradient).ravel()[0]),
    ])
    np.testing.assert_allclose(got_grad, ref_gpc, rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------- DEtime / DiffGenomeKern (Phase 4d)


def test_detime_matches_gpy_values_and_gradients():
    GPy = _gpy()
    X = np.array([
        [0.0, 0.0], [0.25, 0.0], [0.6, 0.0], [1.0, 0.0],
        [0.0, 1.0], [0.25, 1.0], [0.6, 1.0], [1.0, 1.0],
    ])
    Xp = np.array([[0.4]])

    ref_base = GPy.kern.RBF(1, variance=0.9, lengthscale=0.85)
    ref = GPy.kern.DEtime(ref_base, idx_p=2, Xp=Xp, index_dim=-1)
    got = gpc.kern.DEtime(gpc.kern.RBF(1, variance=0.9, lengthscale=0.85), idx_p=2, Xp=Xp, index_dim=-1)

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(251)
    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    got_grad = np.asarray(got._grad_params(X, cov)).ravel()
    # GPy's DEtime.update_gradients_full calls SplitKern.update_gradients_full on single-branch
    # slices X[:idx_p] and X[idx_start:idx_end], which index_to_slices treats as same-branch.
    # Verify gpc's analytic gradients against central finite differences of GPy's own ref.K(X).
    eps = 1e-6
    l = 0.85
    ref_base.lengthscale = l + eps
    Kp_l = ref.K(X)
    ref_base.lengthscale = l - eps
    Km_l = ref.K(X)
    ref_base.lengthscale = l
    fd_dl = np.sum(cov * (Kp_l - Km_l)) / (2.0 * eps)

    ref_base.variance = 0.9 + eps
    Kp_v = ref.K(X)
    ref_base.variance = 0.9 - eps
    Km_v = ref.K(X)
    ref_base.variance = 0.9
    fd_dv = np.sum(cov * (Kp_v - Km_v)) / (2.0 * eps)

    fd_gpc = np.array([fd_dl * (-0.5 * l**3), fd_dv])
    np.testing.assert_allclose(got_grad, fd_gpc, rtol=1e-6, atol=1e-8)


def test_split_and_detime_validation_and_export():
    assert "SplitKern" in gpc.kern.__all__
    assert "DEtime" in gpc.kern.__all__
    assert "DiffGenomeKern" in gpc.kern.__all__
    assert gpc.kern.DiffGenomeKern is gpc.kern.DEtime
    with pytest.raises(ValueError):
        gpc.kern.SplitKern(gpc.kern.RBF(1), [0.1, 0.2])
    with pytest.raises(ValueError):
        gpc.kern.DEtime(gpc.kern.RBF(1), -1, [0.5])
