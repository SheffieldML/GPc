"""CIP-004A Phase 2: GPy 1.16rc2 parity for the spectral periodic kernels.

Phase 2a/2b cover PeriodicExponential: K(X), K(X, X2) and the diagonal, and the parameter
gradients (variance, lengthscale, period) against GPy's update_gradients_full. Phase 2c
covers PeriodicMatern32 and Phase 2d covers PeriodicMatern52 with the same checks.
GPy-comparison tests skip when GPy is not importable; descriptor tests always run.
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


# ---------------------------------------------------------------------------
# CIP-004A Phase 2c: PeriodicMatern32 (GPy periodic.py), same checks as above.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variance,lengthscale,period,n_freq,lower,upper", CASES)
def test_periodic_matern32_matches_gpy(variance, lengthscale, period, n_freq, lower, upper):
    GPy = _gpy()
    kw = dict(
        variance=variance,
        lengthscale=lengthscale,
        period=period,
        n_freq=n_freq,
        lower=lower,
        upper=upper,
    )
    ref = GPy.kern.PeriodicMatern32(input_dim=1, **kw)
    got = gpc.kern.PeriodicMatern32(1, **kw)

    X = np.linspace(lower - 1.5, upper + 1.5, 25)[:, None]
    X2 = np.linspace(lower - 0.5, upper + 2.0, 17)[:, None]

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(_gpc_diag(got, X), ref.Kdiag(X), rtol=1e-7, atol=1e-9)


def _fd_grad_params(cls, kw, X, cov, X2=None, eps=1e-6):
    """Central differences of sum(cov * K) through gpc's own K, for variance, lengthscale, period."""
    out = []
    for name in ("variance", "lengthscale", "period"):
        def total(value):
            k = cls(1, **{**kw, name: value})
            K = np.asarray(k.K(X) if X2 is None else k.K(X, X2))
            return float(np.sum(cov * K))
        out.append((total(kw[name] + eps) - total(kw[name] - eps)) / (2.0 * eps))
    return np.array(out)


@pytest.mark.parametrize("variance,lengthscale,period,n_freq,lower,upper", CASES)
def test_periodic_matern32_gradients_match_gpy(variance, lengthscale, period, n_freq, lower, upper):
    """Parameter gradients of sum(cov * K) for PeriodicMatern32 (Phase 2c).

    gpc's analytic gradients are checked against central differences of gpc's own K for every
    parameter set. They are compared to GPy's update_gradients_full wherever GPy returns a
    finite value: for (0.5, 2.5, 1.2, 4, -1, 3) GPy's period gradient is NaN, self and cross.
    """
    GPy = _gpy()
    kw = dict(
        variance=variance,
        lengthscale=lengthscale,
        period=period,
        n_freq=n_freq,
        lower=lower,
        upper=upper,
    )
    ref = GPy.kern.PeriodicMatern32(input_dim=1, **kw)
    got = gpc.kern.PeriodicMatern32(1, **kw)
    rng = np.random.default_rng(54321)

    X = np.linspace(lower - 1.0, upper + 1.0, 14)[:, None]
    X2 = np.linspace(lower - 0.5, upper + 1.5, 9)[:, None]

    for cov, Xb, X2b in (
        (rng.standard_normal((X.shape[0], X2.shape[0])), X, X2),
        (rng.standard_normal((X.shape[0], X.shape[0])), X, None),
    ):
        if X2b is None:
            ref.update_gradients_full(cov, Xb)
        else:
            ref.update_gradients_full(cov, Xb, X2b)
        ref_grad = np.array(
            [
                float(np.ravel(ref.variance.gradient)[0]),
                float(np.ravel(ref.lengthscale.gradient)[0]),
                float(np.ravel(ref.period.gradient)[0]),
            ]
        )
        got_grad = got._grad_params(Xb, cov) if X2b is None else got._grad_params(Xb, cov, X2b)
        fd = _fd_grad_params(gpc.kern.PeriodicMatern32, kw, Xb, cov, X2b)
        np.testing.assert_allclose(got_grad, fd, rtol=1e-6, atol=1e-7)
        finite = np.isfinite(ref_grad)
        np.testing.assert_allclose(got_grad[finite], ref_grad[finite], rtol=1e-6, atol=1e-8)


def test_periodic_matern32_is_periodic_in_gpc():
    period = 2.5
    got = gpc.kern.PeriodicMatern32(1, lengthscale=0.8, period=period, n_freq=6)
    X = np.linspace(-1.0, 4.0, 15)[:, None]
    np.testing.assert_allclose(
        np.asarray(got.K(X + period, X)), np.asarray(got.K(X, X)), rtol=0, atol=1e-10
    )


def test_periodic_matern32_requires_1d():
    with pytest.raises(ValueError):
        gpc.kern.PeriodicMatern32(2)


def test_periodic_matern32_descriptor_parts():
    k = gpc.kern.PeriodicMatern32(1, variance=2.0, lengthscale=0.5, period=3.0, n_freq=4)
    parts = k.to_parts()
    assert len(parts) == 1
    assert parts[0]["type"] == "periodicmatern32"
    assert parts[0]["variance"] == 2.0
    assert parts[0]["lengthscale"] == 0.5
    assert parts[0]["period"] == 3.0
    assert parts[0]["n_freq"] == 4.0


# ---------------------------------------------------------------------------
# CIP-004A Phase 2d: PeriodicMatern52 (GPy periodic.py), same checks as above.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variance,lengthscale,period,n_freq,lower,upper", CASES)
def test_periodic_matern52_matches_gpy(variance, lengthscale, period, n_freq, lower, upper):
    GPy = _gpy()
    kw = dict(
        variance=variance,
        lengthscale=lengthscale,
        period=period,
        n_freq=n_freq,
        lower=lower,
        upper=upper,
    )
    ref = GPy.kern.PeriodicMatern52(input_dim=1, **kw)
    got = gpc.kern.PeriodicMatern52(1, **kw)

    X = np.linspace(lower - 1.5, upper + 1.5, 25)[:, None]
    X2 = np.linspace(lower - 0.5, upper + 2.0, 17)[:, None]

    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(_gpc_diag(got, X), ref.Kdiag(X), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("variance,lengthscale,period,n_freq,lower,upper", CASES)
def test_periodic_matern52_gradients_match_gpy(variance, lengthscale, period, n_freq, lower, upper):
    """Parameter gradients of sum(cov * K) for PeriodicMatern52 (Phase 2d).

    gpc's analytic gradients are checked against central differences of gpc's own K for every
    parameter set, and compared to GPy's update_gradients_full wherever GPy returns a finite
    value (see the Phase 2c note on NaN period gradients in GPy 1.16rc2).
    """
    GPy = _gpy()
    kw = dict(
        variance=variance,
        lengthscale=lengthscale,
        period=period,
        n_freq=n_freq,
        lower=lower,
        upper=upper,
    )
    ref = GPy.kern.PeriodicMatern52(input_dim=1, **kw)
    got = gpc.kern.PeriodicMatern52(1, **kw)
    rng = np.random.default_rng(97531)

    X = np.linspace(lower - 1.0, upper + 1.0, 14)[:, None]
    X2 = np.linspace(lower - 0.5, upper + 1.5, 9)[:, None]

    for cov, Xb, X2b in (
        (rng.standard_normal((X.shape[0], X2.shape[0])), X, X2),
        (rng.standard_normal((X.shape[0], X.shape[0])), X, None),
    ):
        if X2b is None:
            ref.update_gradients_full(cov, Xb)
        else:
            ref.update_gradients_full(cov, Xb, X2b)
        ref_grad = np.array(
            [
                float(np.ravel(ref.variance.gradient)[0]),
                float(np.ravel(ref.lengthscale.gradient)[0]),
                float(np.ravel(ref.period.gradient)[0]),
            ]
        )
        got_grad = got._grad_params(Xb, cov) if X2b is None else got._grad_params(Xb, cov, X2b)
        fd = _fd_grad_params(gpc.kern.PeriodicMatern52, kw, Xb, cov, X2b)
        np.testing.assert_allclose(got_grad, fd, rtol=1e-6, atol=1e-7)
        finite = np.isfinite(ref_grad)
        np.testing.assert_allclose(got_grad[finite], ref_grad[finite], rtol=1e-6, atol=1e-8)


def test_periodic_matern52_is_periodic_in_gpc():
    period = 2.5
    got = gpc.kern.PeriodicMatern52(1, lengthscale=0.8, period=period, n_freq=6)
    X = np.linspace(-1.0, 4.0, 15)[:, None]
    np.testing.assert_allclose(
        np.asarray(got.K(X + period, X)), np.asarray(got.K(X, X)), rtol=0, atol=1e-10
    )


def test_periodic_matern52_requires_1d():
    with pytest.raises(ValueError):
        gpc.kern.PeriodicMatern52(2)


def test_periodic_matern52_descriptor_parts():
    k = gpc.kern.PeriodicMatern52(1, variance=2.0, lengthscale=0.5, period=3.0, n_freq=4)
    parts = k.to_parts()
    assert len(parts) == 1
    assert parts[0]["type"] == "periodicmatern52"
    assert parts[0]["variance"] == 2.0
    assert parts[0]["lengthscale"] == 0.5
    assert parts[0]["period"] == 3.0
    assert parts[0]["n_freq"] == 4.0


# ---------------------------------------------------------------------------
# CIP-0066 Phase 2: AperiodicMatern32/52 (GPy 1.20 periodic.py). K = Matern - PeriodicMatern
# with shared variance and lengthscale. GPy comparisons skip on GPy releases without them.
# ---------------------------------------------------------------------------

APERIODIC = [
    ("AperiodicMatern32", "Matern32", "PeriodicMatern32", "aperiodicmatern32"),
    ("AperiodicMatern52", "Matern52", "PeriodicMatern52", "aperiodicmatern52"),
]


def _gpy_aperiodic(name):
    GPy = _gpy()
    if not hasattr(GPy.kern, name):
        pytest.skip(f"GPy {GPy.__version__} has no {name} (added in GPy 1.20)")
    return getattr(GPy.kern, name)


@pytest.mark.parametrize("name,whole,periodic,_type", APERIODIC)
@pytest.mark.parametrize("variance,lengthscale,period,n_freq,lower,upper", CASES)
def test_aperiodic_matern_is_matern_minus_periodic(
    name, whole, periodic, _type, variance, lengthscale, period, n_freq, lower, upper
):
    kw = dict(period=period, n_freq=n_freq, lower=lower, upper=upper)
    got = getattr(gpc.kern, name)(1, variance=variance, lengthscale=lengthscale, **kw)
    w = getattr(gpc.kern, whole)(1, variance=variance, lengthscale=lengthscale)
    p = getattr(gpc.kern, periodic)(1, variance=variance, lengthscale=lengthscale, **kw)
    X = np.linspace(lower - 1.5, upper + 1.5, 21)[:, None]
    X2 = np.linspace(lower - 0.5, upper + 2.0, 13)[:, None]
    np.testing.assert_allclose(
        np.asarray(got.K(X, X2)), np.asarray(w.K(X, X2)) - np.asarray(p.K(X, X2)), rtol=1e-10, atol=1e-12
    )
    K = np.asarray(got.K(X))
    np.testing.assert_allclose(K, K.T, rtol=0, atol=1e-12)
    # The RKHS complement is a covariance only on [lower, upper]; outside it K - K_p can be indefinite.
    Xin = np.linspace(lower, upper, 21)[:, None]
    Kin = np.asarray(got.K(Xin))
    assert np.linalg.eigvalsh(Kin).min() > -1e-8 * np.abs(Kin).max()


@pytest.mark.parametrize("name,whole,periodic,_type", APERIODIC)
@pytest.mark.parametrize("variance,lengthscale,period,n_freq,lower,upper", CASES)
def test_aperiodic_matern_matches_gpy(
    name, whole, periodic, _type, variance, lengthscale, period, n_freq, lower, upper
):
    ref_cls = _gpy_aperiodic(name)
    kw = dict(
        variance=variance, lengthscale=lengthscale, period=period, n_freq=n_freq, lower=lower, upper=upper
    )
    ref = ref_cls(input_dim=1, **kw)
    got = getattr(gpc.kern, name)(1, **kw)
    X = np.linspace(lower - 1.5, upper + 1.5, 25)[:, None]
    X2 = np.linspace(lower - 0.5, upper + 2.0, 17)[:, None]
    np.testing.assert_allclose(np.asarray(got.K(X)), ref.K(X), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(np.asarray(got.K(X, X2)), ref.K(X, X2), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(_gpc_diag(got, X), ref.Kdiag(X), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("name,whole,periodic,_type", APERIODIC)
@pytest.mark.parametrize("variance,lengthscale,period,n_freq,lower,upper", CASES)
def test_aperiodic_matern_gradients(
    name, whole, periodic, _type, variance, lengthscale, period, n_freq, lower, upper
):
    """Analytic gradients against central differences of gpc's K, and GPy where finite."""
    kw = dict(
        variance=variance, lengthscale=lengthscale, period=period, n_freq=n_freq, lower=lower, upper=upper
    )
    cls = getattr(gpc.kern, name)
    got = cls(1, **kw)
    rng = np.random.default_rng(24680)
    X = np.linspace(lower - 1.0, upper + 1.0, 14)[:, None]
    X2 = np.linspace(lower - 0.5, upper + 1.5, 9)[:, None]
    try:
        import GPy
    except ImportError:
        GPy = None
    ref = getattr(GPy.kern, name)(input_dim=1, **kw) if GPy and hasattr(GPy.kern, name) else None
    for cov, Xb, X2b in (
        (rng.standard_normal((X.shape[0], X2.shape[0])), X, X2),
        (rng.standard_normal((X.shape[0], X.shape[0])), X, None),
    ):
        got_grad = got._grad_params(Xb, cov) if X2b is None else got._grad_params(Xb, cov, X2b)
        fd = _fd_grad_params(cls, kw, Xb, cov, X2b)
        np.testing.assert_allclose(got_grad, fd, rtol=1e-6, atol=1e-7)
        if ref is not None:
            if X2b is None:
                ref.update_gradients_full(cov, Xb)
            else:
                ref.update_gradients_full(cov, Xb, X2b)
            ref_grad = np.array(
                [
                    float(np.ravel(ref.variance.gradient)[0]),
                    float(np.ravel(ref.lengthscale.gradient)[0]),
                    float(np.ravel(ref.period.gradient)[0]),
                ]
            )
            finite = np.isfinite(ref_grad)
            np.testing.assert_allclose(got_grad[finite], ref_grad[finite], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("name,whole,periodic,_type", APERIODIC)
def test_aperiodic_matern_requires_1d(name, whole, periodic, _type):
    with pytest.raises(ValueError):
        getattr(gpc.kern, name)(2)


@pytest.mark.parametrize("name,whole,periodic,_type", APERIODIC)
def test_aperiodic_matern_descriptor_parts(name, whole, periodic, _type):
    k = getattr(gpc.kern, name)(1, variance=2.0, lengthscale=0.5, period=3.0, n_freq=4)
    parts = k.to_parts()
    assert len(parts) == 1
    assert parts[0]["type"] == _type
    assert parts[0]["variance"] == 2.0
    assert parts[0]["lengthscale"] == 0.5
    assert parts[0]["period"] == 3.0
    assert parts[0]["n_freq"] == 4.0
