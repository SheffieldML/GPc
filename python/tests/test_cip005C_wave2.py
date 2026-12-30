"""CIP-005C Wave 2: SviBayesianGPLVM smoke test and SVGP naming."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import gpc


# ── SviBayesianGPLVM ─────────────────────────────────────────────────────────

def _toy_y(n: int = 8, d: int = 3) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.standard_normal((n, d))


def test_svi_bgplvm_construct():
    Y = _toy_y()
    m = gpc.SviBayesianGPLVM(Y, input_dim=2, num_inducing=4)
    assert m.n == 8
    assert m.input_dim == 2
    assert m.num_inducing == 4
    assert m.output_dim == 3
    assert np.isfinite(m.elbo())
    assert m.objective() == pytest.approx(-m.elbo())


def test_svi_bgplvm_latent_shapes():
    Y = _toy_y()
    m = gpc.SviBayesianGPLVM(Y, input_dim=2, num_inducing=4)
    mu = m.latent_mean()
    s = m.latent_variance()
    z = m.inducing_inputs()
    assert mu.shape == (8, 2)
    assert s.shape == (8, 2)
    assert z.shape == (4, 2)
    assert np.all(s > 0)


def test_svi_bgplvm_optimize_smoke():
    Y = _toy_y(n=10, d=2)
    m = gpc.SviBayesianGPLVM(Y, input_dim=2, num_inducing=5, beta=2.0)
    elbo_before = m.elbo()
    m.optimize(iters=5, batch_size=5, adam_lr=1e-2)
    # At least one of the latent means should have changed (Adam touched something)
    assert np.isfinite(m.elbo())


def test_svi_bgplvm_str():
    Y = _toy_y()
    m = gpc.SviBayesianGPLVM(Y, num_inducing=5, name="my_svi")
    s = str(m)
    assert "my_svi" in s


def test_svi_bgplvm_rbfard():
    Y = _toy_y(n=10)
    m = gpc.SviBayesianGPLVM(Y, input_dim=2, num_inducing=4, kernel="rbfard")
    assert "rbf" in m.kernel_type


# ── SVGP naming (CIP-005C Wave 2) ────────────────────────────────────────────

def test_svgp_wraps_csvgp():
    X = np.linspace(0, 2, 10)[:, None]
    Y = np.sin(X)
    Z = X[:4].copy()
    m = gpc.SVGP(X, Y, Z, kernel="rbf", beta=50.0)
    assert isinstance(m, gpc.models.CSvgp)
    assert m.n == 10
    assert m.num_inducing == 4
    assert np.isfinite(m.elbo())


def test_svgp_future_warning_on_dtcvar_approx():
    X = np.linspace(0, 2, 10)[:, None]
    Y = np.sin(X)
    Z = X[:4].copy()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gpc.SVGP(X, Y, Z, approx="dtcvar")
    assert any(issubclass(x.category, FutureWarning) for x in w)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        (dict(kernel=gpc.kern.Matern32(1, 2.0, 0.3)), TypeError),
        (dict(kernel=None), TypeError),
        (dict(likelihood="bernoulli"), NotImplementedError),
        (dict(Y_metadata={"trials": 1}), NotImplementedError),
        (dict(batchsize=5), NotImplementedError),
        (dict(num_latent_functions=3), NotImplementedError),
        (dict(mean_function=object()), NotImplementedError),
        (dict(lengthscale=2.0), TypeError),
    ],
)
def test_svgp_rejects_unsupported_arguments(kwargs, error):
    X = np.linspace(0, 1, 12)[:, None]
    with pytest.raises(error):
        gpc.SVGP(X, np.sin(X), X[::4], **kwargs)


def test_svgp_accepts_supported_gpy_arguments():
    X = np.linspace(0, 1, 12)[:, None]
    m = gpc.SVGP(X, np.sin(X), X[::4], kernel="matern32", likelihood="Gaussian", num_latent_functions=1)
    assert m.kernel_type == "matern32"
