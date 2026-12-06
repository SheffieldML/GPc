"""CIP-004B Phase 4: gpc.kern.sde_* + gpc.models.StateSpace façade.

GPy-comparison tests skip when GPy is not importable (or lacks sde_* / StateSpace).
Descriptor, covariance, façade, and dense-GP agreement tests always run.
"""

from __future__ import annotations

import numpy as np
import pytest

import gpc
from gpc import OptimiserEvent, OptimiserPhase


def _gpy():
    return pytest.importorskip("GPy")


def _gpy_sde_kern(name: str):
    GPy = _gpy()
    if not hasattr(GPy.kern, name):
        pytest.skip(f"GPy.kern.{name} not available")
    return getattr(GPy.kern, name)


def _gpy_state_space():
    GPy = _gpy()
    if not hasattr(GPy.models, "StateSpace"):
        pytest.skip("GPy.models.StateSpace not available")
    return GPy.models.StateSpace


def _toy_series(n: int = 12):
    t = 0.2 * np.arange(n, dtype=float)[:, None]
    y = (np.sin(t) + 0.1 * (np.arange(n) % 3)[:, None]).astype(float)
    return t, y


def _sde_mats(k):
    return [np.asarray(x) for x in k.sde()[:6]]


def _assert_sde_mats_close(got, ref, *, rtol=1e-8, atol=1e-10):
    for lab, a, b in zip("F L Qc H Pinf P0".split(), got, ref):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, err_msg=lab)


# ---------------------------------------------------------------- descriptors


@pytest.mark.parametrize(
    "cls,kwargs",
    [
        (gpc.kern.sde_Exponential, {"variance": 1.2, "lengthscale": 0.7}),
        (gpc.kern.sde_Matern32, {"variance": 0.8, "lengthscale": 1.1}),
        (gpc.kern.sde_Matern52, {"variance": 1.0, "lengthscale": 0.5}),
        (gpc.kern.sde_RBF, {"variance": 1.0, "lengthscale": 0.9, "approx_order": 4}),
        (gpc.kern.sde_White, {"variance": 0.3}),
        (gpc.kern.sde_Bias, {"variance": 0.4}),
        (gpc.kern.sde_Brownian, {"variance": 0.6}),
        (gpc.kern.sde_Linear, {"variance": 0.5, "t0": 0.0}),
        (
            gpc.kern.sde_StdPeriodic,
            {"variance": 1.0, "period": 2.0, "lengthscale": 0.8, "approx_order": 5},
        ),
    ],
)
def test_sde_descriptor_exports_matrices(cls, kwargs):
    k = cls(1, **kwargs)
    F, L, Qc, H, Pinf, P0, dF, dQc, dPinf, dP0 = k.sde()
    assert F.ndim == 2 and F.shape[0] == F.shape[1]
    assert H.shape[0] == 1 and H.shape[1] == F.shape[0]
    assert Pinf.shape == F.shape and P0.shape == F.shape
    assert len(dF) >= 1
    assert len(dF) == len(dQc) == len(dPinf) == len(dP0)


def test_sde_ratquad_refuses_like_gpy():
    k = gpc.kern.sde_RatQuad(1, variance=1.0, lengthscale=1.0, power=2.0)
    with pytest.raises(gpc.GpcError):
        k.sde()


def test_sde_requires_1d_input_dim():
    with pytest.raises(ValueError):
        gpc.kern.sde_Exponential(2)


def test_plain_rbf_has_no_sde():
    with pytest.raises(gpc.GpcError):
        gpc.kern.RBF(1).sde()


# ---------------------------------------------------------------- covariance parity (Markov)


@pytest.mark.parametrize(
    "gpc_cls,gpy_name",
    [
        (gpc.kern.sde_Exponential, "sde_Exponential"),
        (gpc.kern.sde_Matern32, "sde_Matern32"),
        (gpc.kern.sde_Matern52, "sde_Matern52"),
    ],
)
def test_sde_markov_covariance_matches_base(gpc_cls, gpy_name):
    """sde_* Markov kernels share covariance with their dense counterparts."""
    del gpy_name
    t = np.array([[0.0], [0.5], [1.2], [2.0]])
    ks = gpc_cls(1, variance=1.3, lengthscale=0.8)
    dense_map = {
        gpc.kern.sde_Exponential: gpc.kern.Exponential,
        gpc.kern.sde_Matern32: gpc.kern.Matern32,
        gpc.kern.sde_Matern52: gpc.kern.Matern52,
    }
    kd = dense_map[gpc_cls](1, variance=1.3, lengthscale=0.8)
    np.testing.assert_allclose(np.asarray(ks.K(t)), np.asarray(kd.K(t)), rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------- StateSpace façade


def test_statespace_ll_matches_gpregression_exponential():
    t, y = _toy_series(12)
    noise = 0.15
    k = gpc.kern.sde_Exponential(1, variance=1.0, lengthscale=1.0)
    ss = gpc.models.StateSpace(t, y, kernel=k, noise_variance=noise)
    m = gpc.models.GPRegression(
        t,
        y,
        kernel=gpc.kern.Exponential(1, variance=1.0, lengthscale=1.0),
        likelihood=gpc.likelihoods.Gaussian(variance=noise),
    )
    np.testing.assert_allclose(ss.log_likelihood(), -m.objective(), rtol=1e-8, atol=1e-8)


def test_statespace_optimize_and_predict_smoke():
    t, y = _toy_series(10)
    k = gpc.kern.sde_Matern32(1, variance=1.0, lengthscale=0.8)
    ss = gpc.models.StateSpace(t, y, kernel=k, noise_variance=0.2)
    ll0 = ss.log_likelihood()
    ss.optimize(iters=25)
    assert ss.log_likelihood() >= ll0 - 1e-6
    tnew = np.array([[0.1], [0.9], [1.7]])
    mu, var = ss.predict(tnew)
    assert mu.shape == (3, 1) and var.shape == (3, 1)
    assert np.all(np.asarray(var) > 0)
    mu0, var0 = ss.predict_noiseless(tnew)
    np.testing.assert_allclose(mu, mu0)
    np.testing.assert_allclose(np.asarray(var), np.asarray(var0) + ss.noise_variance)


def test_statespace_compound_sde_sum():
    t, y = _toy_series(8)
    k = gpc.kern.sde_Exponential(1, variance=0.7, lengthscale=0.6) + gpc.kern.sde_Bias(
        1, variance=0.2
    )
    ss = gpc.models.StateSpace(t, y, kernel=k, noise_variance=0.1)
    assert np.isfinite(ss.log_likelihood())
    F, *_ = k.sde()
    assert F.shape[0] >= 2


def test_statespace_optimiser_event_callback():
    t, y = _toy_series(8)
    ss = gpc.models.StateSpace(
        t,
        y,
        kernel=gpc.kern.sde_Exponential(1, variance=1.0, lengthscale=0.8),
        noise_variance=0.2,
    )
    events: list[OptimiserEvent] = []

    def _cb(event: OptimiserEvent) -> None:
        events.append(event)

    ss.optimize(iters=15, callback=_cb)
    assert events
    assert any(e.phase == OptimiserPhase.Start for e in events)
    assert any(
        e.phase in (OptimiserPhase.Iter, OptimiserPhase.Converged, OptimiserPhase.MaxIters)
        for e in events
    )


def test_statespace_describe_and_str():
    t, y = _toy_series(6)
    ss = gpc.models.StateSpace(
        t,
        y,
        kernel=gpc.kern.sde_Matern32(1, variance=1.0, lengthscale=0.9),
        noise_variance=0.15,
    )
    desc = ss.describe()
    assert desc.has_log_likelihood
    paths = [p.path for p in desc.params]
    assert any("variance" in p for p in paths)
    assert any("Gaussian_noise.variance" == p for p in paths)
    text = str(ss)
    assert "State space" in text
    assert "Objective" in text


# ---------------------------------------------------------------- optional GPy parity


@pytest.mark.parametrize(
    "gpy_name,gpc_cls,kwargs",
    [
        ("sde_Exponential", gpc.kern.sde_Exponential, {"variance": 1.2, "lengthscale": 0.7}),
        ("sde_Matern32", gpc.kern.sde_Matern32, {"variance": 1.1, "lengthscale": 0.8}),
        ("sde_Matern52", gpc.kern.sde_Matern52, {"variance": 1.1, "lengthscale": 0.8}),
        ("sde_White", gpc.kern.sde_White, {"variance": 0.3}),
        ("sde_Bias", gpc.kern.sde_Bias, {"variance": 0.4}),
        ("sde_Brownian", gpc.kern.sde_Brownian, {"variance": 0.6}),
        (
            "sde_StdPeriodic",
            gpc.kern.sde_StdPeriodic,
            {"variance": 1.0, "period": 2.0, "lengthscale": 0.8, "approx_order": 5},
        ),
        (
            "sde_RBF",
            gpc.kern.sde_RBF,
            {"variance": 1.0, "lengthscale": 0.9, "approx_order": 4},
        ),
    ],
)
def test_sde_matrices_match_gpy(gpy_name, gpc_cls, kwargs):
    cls = _gpy_sde_kern(gpy_name)
    # GPy sde_RBF defaults to balance=True; CIP-004B matches balance=False.
    try:
        ref = cls(input_dim=1, balance=False, **kwargs)
    except TypeError:
        ref = cls(input_dim=1, **kwargs)
    got = gpc_cls(1, **kwargs)
    _assert_sde_mats_close(_sde_mats(got), _sde_mats(ref), rtol=1e-8, atol=1e-10)


def test_statespace_ll_grad_predict_match_gpy():
    StateSpace = _gpy_state_space()
    cls = _gpy_sde_kern("sde_Matern32")
    t, y = _toy_series(10)
    noise = 0.12
    ref_k = cls(input_dim=1, variance=1.0, lengthscale=0.9)
    try:
        ref = StateSpace(t, y, kernel=ref_k)
        ref.Gaussian_noise.variance[:] = noise
    except Exception as exc:  # noqa: BLE001 — skip on API drift
        pytest.skip(f"GPy StateSpace setup failed: {exc}")

    got = gpc.models.StateSpace(
        t,
        y,
        kernel=gpc.kern.sde_Matern32(1, variance=1.0, lengthscale=0.9),
        noise_variance=noise,
    )
    np.testing.assert_allclose(
        got.log_likelihood(),
        float(np.asarray(ref.log_likelihood()).ravel()[0]),
        rtol=1e-6,
        atol=1e-6,
    )

    # Natural-parameter ∂ll/∂θ via finite differences vs GPy.gradient (same sign as dll).
    eps = 1e-6
    gpc_grad = []
    for path in ("variance", "lengthscale", "likelihood.variance"):
        v = got.get_by_path(path)
        got.set_by_path(path, v + eps)
        f1 = got.log_likelihood()
        got.set_by_path(path, v - eps)
        f0 = got.log_likelihood()
        got.set_by_path(path, v)
        gpc_grad.append((f1 - f0) / (2 * eps))
    # GPy flat order: Mat32.variance, Mat32.lengthscale, Gaussian_noise.variance
    gpy_grad = np.asarray(ref.gradient).ravel()
    np.testing.assert_allclose(
        [gpc_grad[0], gpc_grad[1], gpc_grad[2]],
        [gpy_grad[0], gpy_grad[1], gpy_grad[2]],
        rtol=1e-4,
        atol=1e-5,
    )

    Xt = np.array([[0.5], [1.5]])
    mu, var = got.predict(Xt)
    mu_r, var_r = ref.predict(Xt)
    np.testing.assert_allclose(np.asarray(mu), np.asarray(mu_r), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(var), np.asarray(var_r), rtol=1e-6, atol=1e-6)
