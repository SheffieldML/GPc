"""CIP-004A Phase 3: GPy 1.16rc2 parity for the linear-basis kernels.

Phase 3a covers LinearFull (GPy linear.py) and Phase 3b covers Spline (GPy spline.py).
Later sub-phases (TruncLinear, BasisFuncKernel family) extend this module.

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


# ---------------------------------------------------------------- Spline (Phase 3b)


def _spline_K(variance, c, X, X2):
    """Reference K = v^2 (1 + (1+c) u u'/16 + (c/3)(|x-x'|^3 - (u^3 + u'^3))/4096) in NumPy."""
    X2 = X if X2 is None else X2
    x = np.asarray(X, dtype=float)[:, 0][:, None]
    x2 = np.asarray(X2, dtype=float)[:, 0][None, :]
    u = x + 8.0
    w = x2 + 8.0
    dist = np.abs(x - x2)
    return variance**2 * (
        1.0
        + (1.0 + c) * u * w / 16.0
        + (c / 3.0) * (dist**3 - (u**3 + w**3)) / 4096.0
    )


def _spline_grads_from_gpy(ref):
    """Gradients in gpc order: variance (v), then c."""
    return np.concatenate([
        np.asarray(ref.variance.gradient, dtype=float).ravel(),
        np.asarray(ref.c.gradient, dtype=float).ravel(),
    ])


def test_spline_matches_gpy_values():
    GPy = _gpy()
    X = _inputs(7, 1, 61) * 4.0  # spread over roughly [-8, 8] so both regimes of |x - x'| appear
    X2 = _inputs(5, 1, 62) * 4.0
    ref = GPy.kern.Spline(1, variance=1.7, c=-0.6)
    got = gpc.kern.Spline(1, variance=1.7, c=-0.6)
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)


def test_spline_defaults_match_gpy():
    GPy = _gpy()
    X = _inputs(6, 1, 63) * 3.0
    ref = GPy.kern.Spline(1)
    got = gpc.kern.Spline(1)
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("variance,c", [(1.0, 1.0), (0.8, -1.4), (2.3, 0.35)])
def test_spline_gradients_match_gpy(variance, c):
    """variance (v) and c gradients of sum(cov * K) against GPy's update_gradients_full."""
    GPy = _gpy()
    X = _inputs(6, 1, 64) * 4.0
    X2 = _inputs(4, 1, 65) * 4.0
    rng = np.random.default_rng(int(1000 * abs(c)) + 7)
    ref = GPy.kern.Spline(1, variance=variance, c=c)
    got = gpc.kern.Spline(1, variance=variance, c=c)

    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    np.testing.assert_allclose(got_grad, _spline_grads_from_gpy(ref), rtol=1e-10, atol=1e-12)

    cov_self = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov_self, X)
    got_grad = np.asarray(got._grad_params(X, cov_self)).ravel()
    np.testing.assert_allclose(got_grad, _spline_grads_from_gpy(ref), rtol=1e-10, atol=1e-12)


def test_spline_gradients_match_finite_differences():
    """Independent check: gpc's gradients agree with central differences of the NumPy reference."""
    variance, c = 1.2, -0.7
    X = _inputs(5, 1, 66) * 4.0
    X2 = _inputs(4, 1, 67) * 4.0
    rng = np.random.default_rng(68)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    got = gpc.kern.Spline(1, variance=variance, c=c)
    analytic = np.asarray(got._grad_params(X, cov, X2)).ravel()
    eps = 1e-6
    fd = np.array([
        np.sum(cov * (_spline_K(variance + eps, c, X, X2) - _spline_K(variance - eps, c, X, X2))) / (2 * eps),
        np.sum(cov * (_spline_K(variance, c + eps, X, X2) - _spline_K(variance, c - eps, X, X2))) / (2 * eps),
    ])
    np.testing.assert_allclose(analytic, fd, rtol=1e-6, atol=1e-8)


def test_spline_matches_numpy_reference():
    X = _inputs(5, 1, 69) * 5.0
    got = gpc.kern.Spline(1, variance=0.9, c=0.4)
    np.testing.assert_allclose(np.asarray(got.K(X)), _spline_K(0.9, 0.4, X, None), rtol=1e-12, atol=1e-12)


def test_spline_active_dims_select_column():
    rng = np.random.default_rng(70)
    X = rng.standard_normal((6, 3)) * 3.0
    got = gpc.kern.Spline(1, variance=1.1, c=0.5, active_dims=[2])
    expected = _spline_K(1.1, 0.5, X[:, [2]], None)
    np.testing.assert_allclose(np.asarray(got.K(X)), expected, rtol=1e-12, atol=1e-12)


def test_spline_descriptor_to_parts():
    k = gpc.kern.Spline(1, variance=2.0, c=-0.5, active_dims=[0])
    parts = k.to_parts()
    assert len(parts) == 1
    assert parts[0]["type"] == "spline"
    assert parts[0]["input_dim"] == 1
    assert parts[0]["variance"] == 2.0
    assert parts[0]["c"] == -0.5
    assert parts[0]["active_dims"] == [0]


def test_spline_validation():
    with pytest.raises(ValueError):
        gpc.kern.Spline(2)


def test_spline_exported():
    assert "Spline" in gpc.kern.__all__
    assert hasattr(gpc.kern, "Spline")
