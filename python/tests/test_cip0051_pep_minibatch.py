"""CIP-0051 tests: Power Expectation Propagation (PEP) and minibatch / uncertain-input models."""

from __future__ import annotations

import numpy as np
import pytest

import gpc


def _make_1d_data(n: int = 24, m: int = 6, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = np.linspace(-2.5, 2.5, n)[:, None]
    Y = np.sin(X) + 0.1 * rng.standard_normal((n, 1))
    Z = np.linspace(-2.0, 2.0, m)[:, None]
    return X, Y, Z


def test_pep_alpha_1_matches_fitc():
    X, Y, Z = _make_1d_data()
    m_fitc = gpc.SparseGPRegression(X, Y, Z, kernel=gpc.kern.RBF(1), approx="fitc")
    m_pep = gpc.SparseGPRegression(X, Y, Z, kernel=gpc.kern.RBF(1), approx="pep", alpha=1.0)
    assert np.isclose(-m_pep.objective(), -m_fitc.objective(), rtol=1e-10, atol=1e-10)
    Xnew = np.linspace(-3.0, 3.0, 10)[:, None]
    mu_f, var_f = m_fitc.predict(Xnew)
    mu_p, var_p = m_pep.predict(Xnew)
    assert np.allclose(mu_p, mu_f, rtol=1e-10, atol=1e-10)
    assert np.allclose(var_p, var_f, rtol=1e-10, atol=1e-10)


def test_pep_small_alpha_approaches_dtcvar():
    X, Y, Z = _make_1d_data()
    m_vfe = gpc.SparseGPRegression(X, Y, Z, kernel=gpc.kern.RBF(1), approx="dtcvar")
    m_pep = gpc.SparseGPRegression(X, Y, Z, kernel=gpc.kern.RBF(1), approx="pep", alpha=1e-5)
    assert np.isclose(-m_pep.objective(), -m_vfe.objective(), rtol=1e-3, atol=1e-3)


def test_pep_alpha_validation():
    X, Y, Z = _make_1d_data()
    with pytest.raises(Exception):
        gpc.SparseGPRegression(X, Y, Z, kernel=gpc.kern.RBF(1), approx="pep", alpha=0.0)
    with pytest.raises(Exception):
        gpc.SparseGPRegression(X, Y, Z, kernel=gpc.kern.RBF(1), approx="pep", alpha=1.5)


def test_pep_optimize_improves_log_likelihood():
    X, Y, Z = _make_1d_data()
    m = gpc.SparseGPRegression(X, Y, Z, kernel=gpc.kern.RBF(1), approx="pep", alpha=0.5)
    ll0 = -m.objective()
    m.optimize(iters=30)
    ll1 = -m.objective()
    assert ll1 > ll0


def test_pep_matches_gpy():
    GPy = pytest.importorskip("GPy")
    X, Y, Z = _make_1d_data()
    alpha = 0.5

    m_gpc = gpc.SparseGPRegression(X, Y, Z, kernel=gpc.kern.RBF(1), approx="pep", alpha=alpha)
    m_gpc.set_by_path("rbf.variance", 1.2)
    m_gpc.set_by_path("rbf.lengthscale", 0.8)
    m_gpc.set_by_path("Gaussian_noise.variance", 0.15)

    k_gpy = GPy.kern.RBF(1, variance=1.2, lengthscale=0.8)
    m_gpy = GPy.core.SparseGP(
        X,
        Y,
        Z=Z.copy(),
        kernel=k_gpy,
        likelihood=GPy.likelihoods.Gaussian(variance=0.15),
        inference_method=GPy.inference.latent_function_inference.PEP(alpha=alpha),
    )

    assert np.isclose(
        -m_gpc.objective(), float(np.asarray(m_gpy.log_likelihood()).item()), rtol=1e-5, atol=1e-5
    )
    Xnew = np.linspace(-2.0, 2.0, 8)[:, None]
    mu_c, var_c = m_gpc.predict(Xnew)
    mu_g, var_g = m_gpy.predict(Xnew)
    assert np.allclose(mu_c, mu_g, rtol=1e-4, atol=1e-4)
    assert np.allclose(var_c, var_g, rtol=1e-4, atol=1e-4)


def test_bayesian_gplvm_minibatch_smoke():
    rng = np.random.default_rng(7)
    Y = rng.standard_normal((20, 4))
    m = gpc.BayesianGPLVMMiniBatch(
        Y, input_dim=2, num_inducing=6, batchsize=10, stochastic=True
    )
    ll = m.log_likelihood()
    assert np.isfinite(ll)
    ll_sub = m.log_likelihood(batch_indices=np.arange(10))
    assert np.isfinite(ll_sub)
    m.optimize(max_iters=10)
    mu, var = m.predict(m.X_mean[:3])
    assert mu.shape == (3, 4)
    assert var.shape == (3, 4)


def test_sparse_gp_classification_uncertain_input_smoke():
    rng = np.random.default_rng(11)
    X = rng.standard_normal((20, 2))
    Y = (X[:, :1] > 0.0).astype(float)
    X_var = np.full_like(X, 0.05)
    m = gpc.SparseGPClassificationUncertainInput(X, Y, X_variance=X_var, num_inducing=6)
    assert np.isfinite(m.log_likelihood())
    Xnew = rng.standard_normal((5, 2))
    mu0, var0 = m.predict(Xnew)
    mu1, var1 = m.predict(Xnew, X_variance=np.full_like(Xnew, 0.1))
    assert mu0.shape == (5, 1) and var0.shape == (5, 1)
    assert mu1.shape == (5, 1) and var1.shape == (5, 1)
    assert np.all(var1 >= 0.0)
