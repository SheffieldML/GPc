"""CIP-0043 Phase 4: ReLU kernel on the Python surfaces (kern descriptor, GP, sparse GP, GPLVM)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import gpc


def _toy():
    rng = np.random.default_rng(2)
    X = np.linspace(-1.0, 1.0, 16)[:, None]
    Y = np.sin(2.0 * X) + 0.05 * rng.normal(size=X.shape)
    return X, Y


def _relu_numpy(X, X2, var=1.0, w=1.0, b=1.0):
    """Independent oracle: var/(2 pi) sqrt(a a') (sin t + (pi - t) cos t)."""
    a = w * np.sum(X * X, axis=1) + b
    a2 = w * np.sum(X2 * X2, axis=1) + b
    num = w * (X @ X2.T) + b
    den = np.sqrt(np.outer(a, a2))
    th = np.arccos(np.clip(num / den, -1.0, 1.0))
    return var / (2.0 * np.pi) * den * (np.sin(th) + (np.pi - th) * np.cos(th))


def test_relu_K_matches_numpy_oracle():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(7, 3))
    X2 = rng.normal(size=(4, 3))
    k = gpc.kern.ReLU(3, variance=1.7, weight_variance=0.6, bias_variance=0.9)
    np.testing.assert_allclose(
        k.K(X, X2), _relu_numpy(X, X2, 1.7, 0.6, 0.9), rtol=1e-9, atol=1e-10
    )
    K = k.K(X)
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-9


def test_relu_is_half_arccos_order_one_at_unit_parameters():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6, 2))
    ac = gpc.kern.ArcCosine(2, order=1).K(X)
    np.testing.assert_allclose(gpc.kern.ReLU(2).K(X), 0.5 * ac, rtol=1e-9, atol=1e-10)


def test_relu_gp_paths_optimize_predict():
    X, Y = _toy()
    m = gpc.GPRegression(X, Y, kernel="relu")
    assert m.kernel_type == "relu"
    assert any("relu" in p for p in m.param_paths())
    m.set_by_path("relu.weight_variance", 2.0)
    assert m.get_by_path("relu.weight_variance") == pytest.approx(2.0)
    m.set_by_path("relu.bias_variance", 0.5)
    m.set_by_path("relu.variance", 1.25)
    before = m.objective()
    assert np.isfinite(before)
    m.optimize(iters=20)
    assert m.objective() <= before + 1e-6
    mu, var = m.predict(X)
    assert mu.shape == Y.shape and np.all(var >= 0.0)


def test_relu_kern_descriptor_and_ard_in_gp():
    X, Y = _toy()
    X2 = np.hstack([X, np.cos(3 * X)])
    m = gpc.GPRegression(X2, Y, kernel=gpc.kern.ReLU(2, ARD=True) + gpc.kern.White(2))
    assert "reluard" in m.kernel_type
    assert any("inputScale" in p or "input_scale" in p for p in m.param_paths())
    m.optimize(iters=10)
    assert np.isfinite(m.objective())


@pytest.mark.parametrize("inducing", ["points", "weightspace", "hermite"])
def test_relu_sparse_gp(inducing):
    X, Y = _toy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = gpc.models.SparseGPRegression(X, Y, X[:8], kernel="relu", inducing=inducing)
    assert np.isfinite(m.objective())
    m.optimize(iters=15)
    mu, var = m.predict(X)
    assert np.all(np.isfinite(mu)) and np.all(var >= 0.0)


def test_relu_sparse_gp_refusals_name_relu():
    X, Y = _toy()
    with pytest.raises(gpc.GpcError, match=r"E2.*'mlp' or 'relu'"):
        gpc.models.SparseGPRegression(X, Y, X[:8], kernel="rbf", inducing="hermite")
    with pytest.raises(Exception, match="'relu'"):
        gpc.models.SparseGPRegression(X, Y, X[:8], kernel="rbf", inducing="weightspace")


def test_relu_gplvm():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(18, 4))
    m = gpc.models.GPLVM(Y, input_dim=2, kernel="relu")
    assert "relu" in m.kernel_type
    m.optimize(iters=5)
    m2 = gpc.models.GPLVM(Y, input_dim=2, kernel=gpc.kern.ReLU(2) + gpc.kern.White(2))
    assert "relu" in m2.kernel_type
    m2.optimize(iters=5)


def test_relu_collapsed_bayesian_gplvm_refused():
    # No psi statistics for ReLU: the collapsed Bayesian GP-LVM must refuse at construction.
    rng = np.random.default_rng(4)
    Y = rng.normal(size=(18, 4))
    with pytest.raises(gpc.GpcError, match="psi0 not implemented for kernel type relu"):
        gpc.models.BayesianGPLVM(Y, input_dim=2, num_inducing=6, kernel="relu")


def test_bare_list_of_kern_objects_raises_type_error():
    X, Y = _toy()
    with pytest.raises(TypeError, match=r"'\+'"):
        gpc.GPRegression(X, Y, kernel=[gpc.kern.ReLU(1), gpc.kern.White(1)])
    with pytest.raises(TypeError, match=r"'\+'"):
        gpc.GPRegression(X, Y, kernel=[gpc.kern.MLP(1), gpc.kern.White(1)])
