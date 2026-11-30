"""CIP-004A Phase 3: GPy 1.16rc2 parity for the linear-basis kernels.

Phase 3a covers LinearFull (GPy linear.py), 3b covers Spline (GPy spline.py), 3c covers
TruncLinear and TruncLinear_inf (GPy trunclinear.py), and 3d covers the BasisFuncKernel family
(GPy basis_funcs.py).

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


# ---------------------------------------------------- TruncLinear / TruncLinear_inf (Phase 3c)


def _flat_gradient(*params):
    """Concatenate GPy parameter gradients in gpc order (the order of the arguments)."""
    return np.concatenate([np.asarray(p.gradient, dtype=float).ravel() for p in params])


def _trunclinear_K(variances, delta, X, X2):
    """Reference K = sum_q v_q max(0, (x_q - d_q)(x'_q - d_q)) in NumPy."""
    X2 = X if X2 is None else X2
    dim = X.shape[1]
    v = np.broadcast_to(np.asarray(variances, dtype=float), (dim,))
    d = np.broadcast_to(np.asarray(delta, dtype=float), (dim,))
    prod = (X - d)[:, None, :] * (X2 - d)[None, :, :]
    return np.einsum("nmq,q->nm", np.where(prod > 0.0, prod, 0.0), v)


def _trunclinear_inf_K(variances, lower, upper, X, X2):
    """Reference K = sum_q v_q g(x_q, x'_q), g(a, b) = |a-b|^3/6 + ab(u-l) - (a+b)(u^2-l^2)/2 + (u^3-l^3)/3."""
    X2 = X if X2 is None else X2
    dim = X.shape[1]
    v = np.broadcast_to(np.asarray(variances, dtype=float), (dim,))
    a = X[:, None, :]
    b = X2[None, :, :]
    u, l = float(upper), float(lower)
    g = (
        np.abs(a - b) ** 3 / 6.0
        + a * b * (u - l)
        - (a + b) * (u * u - l * l) / 2.0
        + (u**3 - l**3) / 3.0
    )
    return np.einsum("nmq,q->nm", g, v)


@pytest.mark.parametrize("ard", [False, True])
def test_trunclinear_matches_gpy_values_and_gradients(ard):
    GPy = _gpy()
    dim = 2
    variances = np.array([0.8, 1.5]) if ard else np.array([0.8])
    delta = np.array([0.3, -0.2]) if ard else np.array([0.3])
    X = _inputs(7, dim, 71)
    X2 = _inputs(5, dim, 72)
    ref = GPy.kern.TruncLinear(dim, variances=variances.copy(), delta=delta.copy(), ARD=ard)
    got = gpc.kern.TruncLinear(dim, variances=variances, delta=delta, ARD=ard)
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(73)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    np.testing.assert_allclose(got_grad, _flat_gradient(ref.variances, ref.delta), rtol=1e-10, atol=1e-12)

    cov_self = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov_self, X)
    got_grad = np.asarray(got._grad_params(X, cov_self)).ravel()
    np.testing.assert_allclose(got_grad, _flat_gradient(ref.variances, ref.delta), rtol=1e-10, atol=1e-12)


def test_trunclinear_matches_numpy_reference_and_fd_gradients():
    """Independent check on the delta gradient, which GPy and gpc both derive analytically."""
    dim = 2
    variances = np.array([1.1, 0.6])
    delta = np.array([-0.4, 0.5])
    X = _inputs(6, dim, 74)
    X2 = _inputs(4, dim, 75)
    rng = np.random.default_rng(76)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    got = gpc.kern.TruncLinear(dim, variances=variances, delta=delta, ARD=True)
    np.testing.assert_allclose(
        np.asarray(got.K(X, X2)), _trunclinear_K(variances, delta, X, X2), rtol=1e-12, atol=1e-12
    )
    analytic = np.asarray(got._grad_params(X, cov, X2)).ravel()
    eps = 1e-6
    fd = []
    for theta in (variances, delta):
        for p in range(dim):
            vp, vm = variances.copy(), variances.copy()
            dp, dm = delta.copy(), delta.copy()
            if theta is variances:
                vp[p] += eps
                vm[p] -= eps
            else:
                dp[p] += eps
                dm[p] -= eps
            fd.append(np.sum(cov * (_trunclinear_K(vp, dp, X, X2) - _trunclinear_K(vm, dm, X, X2))) / (2 * eps))
    np.testing.assert_allclose(analytic, np.array(fd), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("ard", [False, True])
def test_trunclinear_inf_matches_gpy_values_and_gradients(ard):
    GPy = _gpy()
    dim = 2
    interval = (-0.8, 1.3)
    variances = np.array([0.9, 1.4]) if ard else np.array([0.9])
    X = _inputs(7, dim, 81)
    X2 = _inputs(5, dim, 82)
    ref = GPy.kern.TruncLinear_inf(dim, interval, variances=variances.copy(), ARD=ard)
    got = gpc.kern.TruncLinear_inf(dim, interval=interval, variances=variances, ARD=ard)
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(got.K(X, X2)), _trunclinear_inf_K(variances, *interval, X, X2), rtol=1e-12, atol=1e-12
    )

    rng = np.random.default_rng(83)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    np.testing.assert_allclose(got_grad, _flat_gradient(ref.variances), rtol=1e-10, atol=1e-12)


def test_trunclinear_inf_descriptor_and_validation():
    k = gpc.kern.TruncLinear_inf(2, interval=(0.0, 2.0), variances=[1.0, 2.0], ARD=True, active_dims=[0, 1])
    parts = k.to_parts()
    assert parts[0]["type"] == "trunclinearinf"
    assert parts[0]["lower"] == 0.0 and parts[0]["upper"] == 2.0
    assert parts[0]["variances"] == [1.0, 2.0]
    assert parts[0]["active_dims"] == [0, 1]
    with pytest.raises(ValueError):
        gpc.kern.TruncLinear_inf(1, interval=(1.0, 1.0))
    with pytest.raises(ValueError):
        gpc.kern.TruncLinear_inf(1, interval=(0.0,))
    with pytest.raises(ValueError):
        gpc.kern.TruncLinear_inf(0, interval=(0.0, 1.0))


def test_trunclinear_descriptor_and_validation():
    k = gpc.kern.TruncLinear(3, variances=[1.0, 2.0, 3.0], delta=[0.1, 0.2, 0.3], ARD=True)
    parts = k.to_parts()
    assert parts[0]["type"] == "trunclinear"
    assert parts[0]["ARD"] is True
    assert parts[0]["variances"] == [1.0, 2.0, 3.0]
    assert parts[0]["delta"] == [0.1, 0.2, 0.3]
    # Non-ARD: a scalar expands to one entry; a list of the wrong length is rejected.
    shared = gpc.kern.TruncLinear(3)
    assert shared.to_parts()[0]["variances"] == [1.0]
    with pytest.raises(ValueError):
        gpc.kern.TruncLinear(3, variances=[1.0, 2.0], ARD=True)
    with pytest.raises(ValueError):
        gpc.kern.TruncLinear(0)


def test_trunclinear_exported():
    for name in ("TruncLinear", "TruncLinear_inf"):
        assert name in gpc.kern.__all__
        assert hasattr(gpc.kern, name)


# ---------------------------------------------------- BasisFuncKernel family (Phase 3d)


def _polybasis_K(variances, X, X2):
    """Reference K = sum_i v_i x^i x'^i for i = 0..len(variances)-1."""
    X2 = X if X2 is None else X2
    x = np.asarray(X, dtype=float)[:, 0]
    x2 = np.asarray(X2, dtype=float)[:, 0]
    out = np.zeros((x.size, x2.size))
    for i, v in enumerate(variances):
        out += v * np.outer(x**i, x2**i)
    return out


def _linear_slope_phi(start, stop, x):
    """Basis matrix phi[n, q] = clip(x_n, s_q, t_q) - (s_q + t_q)/2."""
    start = np.asarray(start, dtype=float)
    stop = np.asarray(stop, dtype=float)
    x = np.asarray(x, dtype=float)[:, None]
    clipped = np.minimum(np.maximum(x, start), stop)
    return clipped - (start + stop) / 2.0


def _domain_phi(start, stop, x):
    start = np.asarray(start, dtype=float)
    stop = np.asarray(stop, dtype=float)
    x = np.asarray(x, dtype=float)[:, None]
    return ((start < x) & (x < stop)).astype(float)


def _changepoint_phi(changepoint, x):
    cp = np.asarray(changepoint, dtype=float)
    x = np.asarray(x, dtype=float)[:, None]
    return np.where(cp > x, -1.0, 1.0)


def _logistic_phi(centers, slopes, x):
    c = np.asarray(centers, dtype=float)
    s = np.broadcast_to(np.asarray(slopes, dtype=float), c.shape)
    x = np.asarray(x, dtype=float)[:, None]
    return 1.0 / (1.0 + np.exp(-(x - c) * s))


def _basis_K(phi, variances, x, x2):
    """K = Phi diag(v) Phi'^T with Phi evaluated at x and x2 (one dimension)."""
    P = phi(x)
    P2 = phi(x2)
    return P @ np.diag(np.broadcast_to(np.asarray(variances, dtype=float), (P.shape[1],))) @ P2.T


@pytest.mark.parametrize("ard", [True, False])
def test_polynomial_basis_matches_gpy(ard):
    GPy = _gpy()
    degree = 2
    variance = np.array([0.6, 1.1, 0.4]) if ard else np.array([0.7])
    X = _inputs(7, 1, 91) * 1.2
    X2 = _inputs(5, 1, 92) * 1.2
    ref = GPy.kern.PolynomialBasisFuncKernel(1, degree, variance=variance.copy(), ARD=ard)
    got = gpc.kern.PolynomialBasisFuncKernel(1, degree, variance=variance, ARD=ard)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)
    if ard:
        np.testing.assert_allclose(np.asarray(got.K(X, X2)), _polybasis_K(variance, X, X2), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(93)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    np.testing.assert_allclose(got_grad, _flat_gradient(ref.variance), rtol=1e-10, atol=1e-12)
    cov_self = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov_self, X)
    got_grad = np.asarray(got._grad_params(X, cov_self)).ravel()
    np.testing.assert_allclose(got_grad, _flat_gradient(ref.variance), rtol=1e-10, atol=1e-12)


def test_linear_slope_basis_matches_gpy():
    GPy = _gpy()
    start, stop = [-1.0, 0.2], [0.5, 1.4]
    X = _inputs(7, 1, 101) * 1.2
    X2 = _inputs(5, 1, 102) * 1.2
    ref = GPy.kern.LinearSlopeBasisFuncKernel(1, start, stop, variance=0.9, ARD=False)
    got = gpc.kern.LinearSlopeBasisFuncKernel(1, start, stop, variance=0.9)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(got.K(X, X2)), _basis_K(lambda x: _linear_slope_phi(start, stop, x), [0.9, 0.9], X[:, 0], X2[:, 0]),
        rtol=1e-12, atol=1e-12,
    )

    rng = np.random.default_rng(103)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    np.testing.assert_allclose(got_grad, _flat_gradient(ref.variance), rtol=1e-10, atol=1e-12)


def test_domain_basis_matches_gpy():
    GPy = _gpy()
    start, stop = [-1.0, 0.2], [0.5, 1.4]
    X = _inputs(8, 1, 111) * 1.2
    X2 = _inputs(6, 1, 112) * 1.2
    variance = np.array([0.5, 1.7])
    ref = GPy.kern.DomainKernel(1, start, stop, variance=variance.copy(), ARD=True)
    got = gpc.kern.DomainKernel(1, start, stop, variance=variance, ARD=True)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(got.K(X, X2)), _basis_K(lambda x: _domain_phi(start, stop, x), variance, X[:, 0], X2[:, 0]),
        rtol=1e-12, atol=1e-12,
    )

    rng = np.random.default_rng(113)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    np.testing.assert_allclose(got_grad, _flat_gradient(ref.variance), rtol=1e-10, atol=1e-12)


def test_changepoint_basis_matches_gpy():
    GPy = _gpy()
    changepoint = [-0.5, 0.7, 0.1]
    X = _inputs(8, 1, 121) * 1.2
    X2 = _inputs(6, 1, 122) * 1.2
    variance = np.array([0.8])
    ref = GPy.kern.ChangePointBasisFuncKernel(1, changepoint, variance=variance.copy(), ARD=False)
    got = gpc.kern.ChangePointBasisFuncKernel(1, changepoint, variance=variance, ARD=False)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(123)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    got_grad = np.asarray(got._grad_params(X, cov, X2)).ravel()
    np.testing.assert_allclose(got_grad, _flat_gradient(ref.variance), rtol=1e-10, atol=1e-12)


def test_logistic_basis_matches_gpy_values_and_variance_gradients():
    """GPy's LogisticBasisFuncKernel has no slope gradient (its cross-covariance gradient fails in
    the einsum), so the slopes are checked against finite differences below."""
    GPy = _gpy()
    centers = [-0.5, 0.8]
    slope = np.array([1.4, 0.6])
    X = _inputs(7, 1, 131) * 1.5
    X2 = _inputs(5, 1, 132) * 1.5
    ref = GPy.kern.LogisticBasisFuncKernel(1, centers, variance=0.9, slope=slope.copy(), ARD=False, ARD_slope=True)
    got = gpc.kern.LogisticBasisFuncKernel(1, centers, variance=0.9, slope=slope, ARD=False, ARD_slope=True)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(np.asarray(got.K(X))), ref.Kdiag(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(got.K(X, X2)),
        _basis_K(lambda x: _logistic_phi(centers, slope, x), [0.9, 0.9], X[:, 0], X2[:, 0]),
        rtol=1e-12, atol=1e-12,
    )

    # Self-covariance variance gradient against GPy (symmetric cotangent, as GPy's self path expects).
    rng = np.random.default_rng(133)
    A = rng.standard_normal((X.shape[0], X.shape[0]))
    cov_self = A + A.T
    ref.update_gradients_full(cov_self, X)
    got_grad = np.asarray(got._grad_params(X, cov_self)).ravel()
    np.testing.assert_allclose(got_grad[:1], _flat_gradient(ref.variance), rtol=1e-10, atol=1e-12)


def test_logistic_basis_slope_gradients_match_finite_differences():
    centers = [-0.5, 0.8]
    slope = np.array([1.4, 0.6])
    variance = 0.9
    X = _inputs(6, 1, 141) * 1.5
    X2 = _inputs(4, 1, 142) * 1.5
    rng = np.random.default_rng(143)
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    got = gpc.kern.LogisticBasisFuncKernel(1, centers, variance=variance, slope=slope, ARD=False, ARD_slope=True)
    analytic = np.asarray(got._grad_params(X, cov, X2)).ravel()

    def K_of(v, s):
        return _basis_K(lambda x: _logistic_phi(centers, s, x), [v, v], X[:, 0], X2[:, 0])

    eps = 1e-6
    fd = [np.sum(cov * (K_of(variance + eps, slope) - K_of(variance - eps, slope))) / (2 * eps)]
    for q in range(2):
        sp, sm = slope.copy(), slope.copy()
        sp[q] += eps
        sm[q] -= eps
        fd.append(np.sum(cov * (K_of(variance, sp) - K_of(variance, sm))) / (2 * eps))
    np.testing.assert_allclose(analytic, np.array(fd), rtol=1e-6, atol=1e-8)


def test_logistic_basis_shared_slope_matches_gpy_values():
    GPy = _gpy()
    centers = [-0.5, 0.8]
    X = _inputs(6, 1, 151) * 1.5
    ref = GPy.kern.LogisticBasisFuncKernel(1, centers, variance=0.9, slope=1.1, ARD=False, ARD_slope=False)
    got = gpc.kern.LogisticBasisFuncKernel(1, centers, variance=0.9, slope=1.1, ARD=False, ARD_slope=False)
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-12)
    assert got.to_parts()[0]["slopes"] == [1.1]


def test_basis_active_dims_select_column():
    GPy = _gpy()
    rng = np.random.default_rng(161)
    X = rng.standard_normal((6, 3)) * 1.2
    variance = np.array([0.8, 0.5])
    ref = GPy.kern.PolynomialBasisFuncKernel(1, 1, variance=variance.copy(), ARD=True)
    got = gpc.kern.PolynomialBasisFuncKernel(1, 1, variance=variance, ARD=True, active_dims=[2])
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X[:, [2]]), rtol=1e-12, atol=1e-12)


def test_basis_descriptor_to_parts():
    parts = gpc.kern.PolynomialBasisFuncKernel(1, 2, variance=[1.0, 2.0, 3.0]).to_parts()
    assert parts[0]["type"] == "polybasis" and parts[0]["degree"] == 2
    assert parts[0]["variances"] == [1.0, 2.0, 3.0]
    parts = gpc.kern.LinearSlopeBasisFuncKernel(1, [0.0, 1.0], [1.0, 2.0], variance=0.5).to_parts()
    assert parts[0]["type"] == "linslopebasis"
    assert parts[0]["start"] == [0.0, 1.0] and parts[0]["stop"] == [1.0, 2.0]
    assert parts[0]["variances"] == [0.5]
    parts = gpc.kern.DomainKernel(1, [0.0], [1.0], variance=2.0).to_parts()
    assert parts[0]["type"] == "domain"
    parts = gpc.kern.ChangePointBasisFuncKernel(1, [0.0, 0.5], variance=[1.0, 2.0], ARD=True).to_parts()
    assert parts[0]["type"] == "changepointbasis" and parts[0]["changepoint"] == [0.0, 0.5]
    parts = gpc.kern.LogisticBasisFuncKernel(1, [0.0, 1.0], slope=[1.0, 2.0]).to_parts()
    assert parts[0]["type"] == "logisticbasis"
    assert parts[0]["centers"] == [0.0, 1.0]
    assert parts[0]["slopes"] == [1.0, 2.0]
    assert parts[0]["ARD_slope"] is True


def test_basis_validation():
    with pytest.raises(ValueError):
        gpc.kern.PolynomialBasisFuncKernel(2, 2)
    with pytest.raises(ValueError):
        gpc.kern.PolynomialBasisFuncKernel(1, -1)
    with pytest.raises(ValueError):
        gpc.kern.PolynomialBasisFuncKernel(1, 2, variance=[1.0, 2.0], ARD=True)  # needs degree + 1 = 3
    with pytest.raises(ValueError):
        gpc.kern.LinearSlopeBasisFuncKernel(1, [0.0, 1.0], [1.0], 1.0)
    with pytest.raises(ValueError):
        gpc.kern.LinearSlopeBasisFuncKernel(1, [], [], 1.0)
    with pytest.raises(ValueError):
        gpc.kern.DomainKernel(2, [0.0], [1.0])
    with pytest.raises(ValueError):
        gpc.kern.ChangePointBasisFuncKernel(1, [])
    with pytest.raises(ValueError):
        gpc.kern.LogisticBasisFuncKernel(1, [0.0, 1.0], ARD=True, ARD_slope=False)
    with pytest.raises(ValueError):
        gpc.kern.LogisticBasisFuncKernel(1, [0.0, 1.0], slope=[1.0, 2.0, 3.0], ARD_slope=True)


def test_basis_kernels_exported():
    names = [
        "PolynomialBasisFuncKernel",
        "LinearSlopeBasisFuncKernel",
        "DomainKernel",
        "ChangePointBasisFuncKernel",
        "LogisticBasisFuncKernel",
    ]
    for name in names:
        assert name in gpc.kern.__all__
        assert hasattr(gpc.kern, name)
