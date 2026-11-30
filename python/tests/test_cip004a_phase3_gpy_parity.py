"""CIP-004A Phase 3: GPy 1.16rc2 parity for the linear-basis kernels.

Phase 3a covers LinearFull (GPy linear.py). Later sub-phases (Spline, TruncLinear,
BasisFuncKernel family) extend this module.

GPy-comparison tests skip when GPy is not importable. Descriptor and validation tests
always run. Parameter order for LinearFull is W (row-major, input_dim x rank) followed by
kappa, matching the C++ getParam ordering.
"""

import numpy as np
import pytest

import gpc


def _gpy():
    return pytest.importorskip("GPy")


def _inputs(n, d, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d))


def _gpy_linfull_grads(ref):
    """Flat gradient in gpc order: W row-major, then kappa."""
    return np.concatenate([
        np.asarray(ref.W.gradient, dtype=float).ravel(),
        np.asarray(ref.kappa.gradient, dtype=float).ravel(),
    ])


def _linfull_K(W, kappa, X, X2):
    """Reference K = X (W W^T + diag kappa) X2^T computed directly in NumPy."""
    P = W @ W.T + np.diag(kappa)
    X2 = X if X2 is None else X2
    return X @ P @ X2.T


def _fd_linfull_grads(W, kappa, X, X2, cov, eps=1e-6):
    """Central finite differences of sum(cov * K) over W (row-major) then kappa."""
    d, rank = W.shape
    theta = np.concatenate([W.ravel(), kappa.ravel()])
    grads = np.zeros_like(theta)
    for p in range(theta.size):
        tp = theta.copy()
        tm = theta.copy()
        tp[p] += eps
        tm[p] -= eps
        Kp = _linfull_K(tp[: d * rank].reshape(d, rank), tp[d * rank:], X, X2)
        Km = _linfull_K(tm[: d * rank].reshape(d, rank), tm[d * rank:], X, X2)
        grads[p] = np.sum(cov * (Kp - Km)) / (2.0 * eps)
    return grads


# ---------------------------------------------------------------- LinearFull


def test_linear_full_matches_gpy_values():
    GPy = _gpy()
    rng = np.random.default_rng(3)
    W = rng.standard_normal((3, 2))
    kappa = np.array([0.5, 1.3, 0.08])
    X = _inputs(7, 3, 11)
    X2 = _inputs(5, 3, 12)
    ref = GPy.kern.LinearFull(3, 2, W=W.copy(), kappa=kappa.copy())
    got = gpc.kern.LinearFull(3, 2, W=W, kappa=kappa)
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)


def test_linear_full_defaults_match_gpy():
    GPy = _gpy()
    X = _inputs(6, 2, 5)
    ref = GPy.kern.LinearFull(2, 3)
    got = gpc.kern.LinearFull(2, 3)
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("d,rank", [(2, 2), (3, 1), (4, 3)])
def test_linear_full_gradients_match_gpy(d, rank):
    """W and kappa gradients of sum(cov * K) against GPy's update_gradients_full."""
    GPy = _gpy()
    rng = np.random.default_rng(20261130 + d * 10 + rank)
    W = rng.standard_normal((d, rank))
    kappa = rng.uniform(0.2, 1.5, size=d)
    X = _inputs(6, d, 21)
    X2 = _inputs(4, d, 22)
    ref = GPy.kern.LinearFull(d, rank, W=W.copy(), kappa=kappa.copy())
    got = gpc.kern.LinearFull(d, rank, W=W, kappa=kappa)

    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    np.testing.assert_allclose(got_grad, _gpy_linfull_grads(ref), rtol=1e-10, atol=1e-12)

    cov_self = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov_self, X)
    got_grad = np.asarray(got._grad_params(X, cov_self)).ravel()
    np.testing.assert_allclose(got_grad, _gpy_linfull_grads(ref), rtol=1e-10, atol=1e-12)


def test_linear_full_gradients_match_finite_differences():
    """Independent check: gpc's gradients agree with central differences of its own K."""
    d, rank = 3, 2
    rng = np.random.default_rng(7)
    W = rng.standard_normal((d, rank))
    kappa = rng.uniform(0.2, 1.5, size=d)
    X = _inputs(5, d, 31)
    X2 = _inputs(4, d, 32)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    got = gpc.kern.LinearFull(d, rank, W=W, kappa=kappa)
    analytic = np.asarray(got._grad_params(X, cov, X2)).ravel()
    fd = _fd_linfull_grads(W, kappa, X, X2, cov)
    np.testing.assert_allclose(analytic, fd, rtol=1e-6, atol=1e-8)


def test_linear_full_matches_numpy_reference():
    rng = np.random.default_rng(9)
    W = rng.standard_normal((2, 2))
    kappa = np.array([0.4, 0.9])
    X = _inputs(5, 2, 41)
    got = gpc.kern.LinearFull(2, 2, W=W, kappa=kappa)
    np.testing.assert_allclose(np.asarray(got.K(X)), _linfull_K(W, kappa, X, None), rtol=1e-12, atol=1e-12)


def test_linear_full_active_dims_select_columns():
    rng = np.random.default_rng(13)
    W = rng.standard_normal((2, 1))
    kappa = np.array([0.6, 1.1])
    X = _inputs(6, 3, 51)
    # input_dim counts the active columns (as for RBF(1, active_dims=[1]) elsewhere in the tests).
    got = gpc.kern.LinearFull(2, 1, W=W, kappa=kappa, active_dims=[0, 2])
    expected = _linfull_K(W, kappa, X[:, [0, 2]], None)
    np.testing.assert_allclose(np.asarray(got.K(X)), expected, rtol=1e-12, atol=1e-12)


def test_linear_full_descriptor_to_parts():
    W = [[0.7, -0.4], [0.3, 0.9], [-0.6, 0.25]]
    kappa = [0.5, 1.3, 0.08]
    k = gpc.kern.LinearFull(3, 2, W=W, kappa=kappa)
    parts = k.to_parts()
    assert len(parts) == 1
    assert parts[0]["type"] == "linfull"
    assert parts[0]["input_dim"] == 3
    assert parts[0]["rank"] == 2
    assert parts[0]["W"] == W
    assert parts[0]["kappa"] == kappa


def test_linear_full_validation():
    with pytest.raises(ValueError):
        gpc.kern.LinearFull(0)
    with pytest.raises(ValueError):
        gpc.kern.LinearFull(2, 0)
    with pytest.raises(ValueError):
        gpc.kern.LinearFull(3, 2, W=np.ones((2, 2)))
    with pytest.raises(ValueError):
        gpc.kern.LinearFull(3, 2, kappa=[1.0, 2.0])


def test_linear_full_exported():
    assert "LinearFull" in gpc.kern.__all__
    assert hasattr(gpc.kern, "LinearFull")
