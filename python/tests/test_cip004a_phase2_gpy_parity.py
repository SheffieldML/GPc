"""CIP-004A Phase 2a: GPy 1.16rc2 parity for PeriodicExponential (value path).

Compares K(X), K(X, X2) and the diagonal against GPy's PeriodicExponential over
several parameter sets, and the parameter gradients (variance, lengthscale, period)
against GPy's update_gradients_full. GPy-comparison tests skip when GPy is not
importable; descriptor tests always run.
"""

import math

import numpy as np
import pytest

import gpc


def _gpy():
    return pytest.importorskip("GPy")


def _gpc_diag(k, X):
    """Diagonal of the gpc covariance (the façade exposes K, not Kdiag)."""
    return np.diag(np.asarray(k.K(X)))


CASES = [
    # (variance, lengthscale, period, n_freq, lower, upper)
    (1.0, 1.0, 2.0 * math.pi, 10, 0.0, 4.0 * math.pi),  # GPy defaults
    (2.3, 0.7, 3.0, 6, 0.0, 4.0 * math.pi),
    (0.5, 2.5, 1.2, 4, -1.0, 3.0),
    (1.8, 0.2, 5.0, 12, 0.0, 10.0),
]


@pytest.mark.parametrize("variance,lengthscale,period,n_freq,lower,upper", CASES)
def test_periodic_exponential_matches_gpy(variance, lengthscale, period, n_freq, lower, upper):
    GPy = _gpy()
    kw = dict(
        variance=variance,
        lengthscale=lengthscale,
        period=period,
        n_freq=n_freq,
        lower=lower,
        upper=upper,
    )
    ref = GPy.kern.PeriodicExponential(input_dim=1, **kw)
    got = gpc.kern.PeriodicExponential(1, **kw)

    # Inputs both inside and outside [lower, upper]; the identity K = F G^-1 F^T is exact everywhere.
    X = np.linspace(lower - 1.5, upper + 1.5, 25)[:, None]
    X2 = np.linspace(lower - 0.5, upper + 2.0, 17)[:, None]

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(_gpc_diag(got, X), ref.Kdiag(X), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("variance,lengthscale,period,n_freq,lower,upper", CASES)
def test_periodic_exponential_gradients_match_gpy(variance, lengthscale, period, n_freq, lower, upper):
    """Parameter gradients of sum(cov * K) against GPy's update_gradients_full (Phase 2b)."""
    GPy = _gpy()
    kw = dict(
        variance=variance,
        lengthscale=lengthscale,
        period=period,
        n_freq=n_freq,
        lower=lower,
        upper=upper,
    )
    ref = GPy.kern.PeriodicExponential(input_dim=1, **kw)
    got = gpc.kern.PeriodicExponential(1, **kw)
    rng = np.random.default_rng(12345)

    X = np.linspace(lower - 1.0, upper + 1.0, 14)[:, None]
    X2 = np.linspace(lower - 0.5, upper + 1.5, 9)[:, None]

    # Cross covariance K(X, X2).
    cov = rng.standard_normal((X.shape[0], X2.shape[0]))
    ref.update_gradients_full(cov, X, X2)
    ref_grad = np.array(
        [
            float(np.ravel(ref.variance.gradient)[0]),
            float(np.ravel(ref.lengthscale.gradient)[0]),
            float(np.ravel(ref.period.gradient)[0]),
        ]
    )
    np.testing.assert_allclose(got._grad_params(X, cov, X2), ref_grad, rtol=1e-6, atol=1e-8)

    # Self covariance K(X, X).
    cov = rng.standard_normal((X.shape[0], X.shape[0]))
    ref.update_gradients_full(cov, X)
    ref_grad = np.array(
        [
            float(np.ravel(ref.variance.gradient)[0]),
            float(np.ravel(ref.lengthscale.gradient)[0]),
            float(np.ravel(ref.period.gradient)[0]),
        ]
    )
    np.testing.assert_allclose(got._grad_params(X, cov), ref_grad, rtol=1e-6, atol=1e-8)


def test_periodic_exponential_is_periodic_in_gpc():
    """The spectral basis has frequencies 2*pi*m/period, so K is exactly periodic."""
    period = 2.5
    got = gpc.kern.PeriodicExponential(1, lengthscale=0.8, period=period, n_freq=6)
    X = np.linspace(-1.0, 4.0, 15)[:, None]
    np.testing.assert_allclose(
        np.asarray(got.K(X + period, X)), np.asarray(got.K(X, X)), rtol=0, atol=1e-10
    )


def test_periodic_exponential_requires_1d():
    with pytest.raises(ValueError):
        gpc.kern.PeriodicExponential(2)


def test_periodic_exponential_descriptor_parts():
    k = gpc.kern.PeriodicExponential(1, variance=2.0, lengthscale=0.5, period=3.0, n_freq=4)
    parts = k.to_parts()
    assert len(parts) == 1
    assert parts[0]["type"] == "periodicexp"
    assert parts[0]["variance"] == 2.0
    assert parts[0]["lengthscale"] == 0.5
    assert parts[0]["period"] == 3.0
    assert parts[0]["n_freq"] == 4.0
