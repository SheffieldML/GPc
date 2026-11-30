"""CIP-004A Phase 1: GPy 1.16rc2 parity for WienerVelocity, Fixed, Precomputed, WhiteHeteroscedastic.

GPy-comparison tests skip when GPy is not importable. Descriptor and validation
tests always run.
"""

import numpy as np
import pytest

import gpc


def _gpy():
    return pytest.importorskip("GPy")


def _gpc_diag(k, X):
    """Diagonal of the gpc covariance (the façade exposes K, not Kdiag)."""
    return np.diag(np.asarray(k.K(X)))


def _spd(n: int) -> np.ndarray:
    i = np.arange(n, dtype=float)
    d = i[:, None] - i[None, :]
    return np.exp(-0.5 * d * d / 2.0) + 0.1 * np.eye(n)


# ---------------------------------------------------------------- WienerVelocity


def test_wiener_velocity_matches_gpy_same_sign():
    GPy = _gpy()
    t = np.array([[0.3], [1.1], [2.0], [3.5]])
    sigma = 1.7
    ref = GPy.kern.WienerVelocity(input_dim=1, variance=sigma)
    got = gpc.kern.WienerVelocity(1, variance=sigma)
    np.testing.assert_allclose(np.asarray(got.K(t)), ref.K(t), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(got.K(t, t[::-1])), ref.K(t, t[::-1]), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(_gpc_diag(got, t), ref.Kdiag(t), rtol=1e-10, atol=1e-12)


def test_wiener_velocity_matches_gpy_negative_and_mixed_sign():
    GPy = _gpy()
    # Same-signed negative inputs use |t|; mixed-sign pairs are zero in both libraries.
    t = np.array([[-2.0], [-0.7], [0.4], [1.9]])
    ref = GPy.kern.WienerVelocity(input_dim=1, variance=0.6)
    got = gpc.kern.WienerVelocity(1, variance=0.6)
    np.testing.assert_allclose(np.asarray(got.K(t)), ref.K(t), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(_gpc_diag(got, t), ref.Kdiag(t), rtol=1e-10, atol=1e-12)


def test_wiener_velocity_requires_1d():
    with pytest.raises(ValueError):
        gpc.kern.WienerVelocity(2)


@pytest.mark.parametrize("sigma", [0.6, 1.7])
def test_wiener_velocity_gradients_match_gpy(sigma):
    """Variance gradient of sum(cov * K) against GPy's update_gradients_full (CIP-004A Phase 1).

    GPy's only parameter is the variance, so its gradient is sum(cov * K / variance). Inputs
    cover same-signed positive and negative pairs, mixed signs and the zero input (both libraries
    give zero for any pair involving a sign mismatch, and for the zero input).
    """
    GPy = _gpy()
    rng = np.random.default_rng(20261130)
    t = np.array([[-2.0], [-0.7], [0.0], [0.4], [1.9], [3.1]])
    t2 = np.array([[-1.2], [0.0], [0.8], [2.5]])
    ref = GPy.kern.WienerVelocity(input_dim=1, variance=sigma)
    got = gpc.kern.WienerVelocity(1, variance=sigma)

    cov = rng.standard_normal((t.shape[0], t2.shape[0]))
    ref.update_gradients_full(cov, t, t2)
    got_grad = np.asarray(got._grad_params(t, cov, t2)).ravel()
    np.testing.assert_allclose(got_grad, [float(np.ravel(ref.variance.gradient)[0])], rtol=1e-10, atol=1e-12)

    cov_self = rng.standard_normal((t.shape[0], t.shape[0]))
    ref.update_gradients_full(cov_self, t)
    got_grad = np.asarray(got._grad_params(t, cov_self)).ravel()
    np.testing.assert_allclose(got_grad, [float(np.ravel(ref.variance.gradient)[0])], rtol=1e-10, atol=1e-12)

    # Closed form: K is linear in the variance, so dK/dvariance = K / variance.
    fd_scale = np.sum(cov_self * np.asarray(got.K(t))) / sigma
    np.testing.assert_allclose(got_grad, [fd_scale], rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------- Fixed


def test_fixed_matches_gpy():
    GPy = _gpy()
    n = 5
    C = _spd(n)
    X = np.arange(n, dtype=float)[:, None]
    X2 = np.array([[0.5], [2.5], [4.5]])
    ref = GPy.kern.Fixed(1, C, variance=0.7)
    got = gpc.kern.Fixed(1, C, variance=0.7)
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(_gpc_diag(got, X), ref.Kdiag(X), rtol=1e-12, atol=1e-14)
    # Cross-covariance is zero in both libraries.
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=0, atol=1e-14)


def test_fixed_rejects_wrong_training_size():
    C = _spd(4)
    k = gpc.kern.Fixed(1, C, variance=1.0)
    X_bad = np.arange(6, dtype=float)[:, None]
    with pytest.raises(Exception):
        k.K(X_bad)


def test_fixed_descriptor_to_parts_and_validation():
    C = _spd(3)
    k = gpc.kern.Fixed(1, C, variance=2.0)
    parts = k.to_parts()
    assert len(parts) == 1
    assert parts[0]["type"] == "fixed"
    assert parts[0]["variance"] == 2.0
    assert parts[0]["covariance"] == C.tolist()
    with pytest.raises(ValueError):
        gpc.kern.Fixed(1, np.ones((2, 3)))


# ---------------------------------------------------------------- Precomputed


def test_precomputed_matches_gpy():
    GPy = _gpy()
    C = _spd(4)
    idx = np.array([[0.0], [1.0], [2.0], [3.0], [1.0], [2.0]])
    idx2 = np.array([[3.0], [0.0]])
    ref = GPy.kern.Precomputed(1, C, variance=1.3)
    got = gpc.kern.Precomputed(1, C, variance=1.3)
    np.testing.assert_allclose(np.asarray(got.K(idx)), ref.K(idx), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.asarray(got.K(idx, idx2)), ref.K(idx, idx2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(_gpc_diag(got, idx), ref.Kdiag(idx), rtol=1e-12, atol=1e-14)


def test_precomputed_requires_1d_and_square():
    C = _spd(3)
    with pytest.raises(ValueError):
        gpc.kern.Precomputed(2, C)
    with pytest.raises(ValueError):
        gpc.kern.Precomputed(1, np.ones((2, 3)))


def test_precomputed_descriptor_type():
    k = gpc.kern.Precomputed(1, _spd(2), variance=0.5)
    parts = k.to_parts()
    assert parts[0]["type"] == "precomputed"
    assert parts[0]["variance"] == 0.5


# ---------------------------------------------------------------- WhiteHeteroscedastic


def test_white_hetero_matches_gpy():
    GPy = _gpy()
    vars_ = np.array([0.5, 1.0, 2.0, 0.25])
    n = len(vars_)
    X = np.arange(n, dtype=float)[:, None]
    X2 = np.array([[0.5], [2.5]])
    ref = GPy.kern.WhiteHeteroscedastic(1, n, variance=0.5)
    ref.variance[:] = vars_
    got = gpc.kern.WhiteHeteroscedastic(1, n, variance=vars_.tolist())
    np.testing.assert_allclose(np.asarray(got.K(X)), np.asarray(ref.K(X)), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(_gpc_diag(got, X).ravel(), np.asarray(ref.Kdiag(X)).ravel(), rtol=1e-12, atol=1e-14)
    # Off the training set: zero cross-covariance and zero diagonal.
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), np.asarray(ref.K(X, X2)) * np.ones((n, 2)), rtol=0, atol=1e-14)
    np.testing.assert_allclose(_gpc_diag(got, X2).ravel(), np.zeros(2), rtol=0, atol=1e-14)


def test_white_hetero_scalar_variance_broadcasts():
    k = gpc.kern.WhiteHeteroscedastic(1, 3, variance=0.4)
    parts = k.to_parts()
    assert parts[0]["type"] == "whitehetero"
    assert parts[0]["variances"] == [0.4, 0.4, 0.4]
    assert parts[0]["num_data"] == 3


def test_white_hetero_length_mismatch_rejected():
    with pytest.raises(ValueError):
        gpc.kern.WhiteHeteroscedastic(1, 3, variance=[1.0, 2.0])


def test_new_kernels_exported():
    for name in ("WienerVelocity", "Fixed", "Precomputed", "WhiteHeteroscedastic"):
        assert name in gpc.kern.__all__
        assert hasattr(gpc.kern, name)
