"""CIP-004A Phase 4: GPy 1.16.0rc2 parity for symmetry, grid, and split/branching kernels.

Phase 4a covers Symmetric (GPy symmetric.py). Later sub-phases (GridRBF, SplitKern, DEtime)
extend this module.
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
