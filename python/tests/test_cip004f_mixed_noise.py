"""CIP-004F: MixedNoise and MultioutputLikelihood parity tests against GPy 1.16.0rc2."""

import numpy as np
import pytest

import gpc

GPy = pytest.importorskip("GPy")


def test_mixed_noise_gaussian_gpy_parity():
    gpc_mn = gpc.likelihoods.MixedNoise(
        [gpc.likelihoods.Gaussian(0.2), gpc.likelihoods.Gaussian(0.7)]
    )
    gpy_mn = GPy.likelihoods.MixedNoise(
        [GPy.likelihoods.Gaussian(variance=0.2), GPy.likelihoods.Gaussian(variance=0.7)]
    )

    idx = np.array([[0], [0], [1], [0], [1], [1]])
    meta = {"output_index": idx}

    np.testing.assert_allclose(
        gpc_mn.gaussian_variance(meta), gpy_mn.gaussian_variance(meta), rtol=1e-12
    )

    dL_dKdiag = np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6])
    np.testing.assert_allclose(
        gpc_mn.exact_inference_gradients(dL_dKdiag, meta),
        gpy_mn.exact_inference_gradients(dL_dKdiag, meta),
        rtol=1e-12,
    )

    mu = np.linspace(-1.0, 1.0, 6)[:, None]
    var = np.full((6, 1), 0.3)
    mu_gpc, var_gpc = gpc_mn.predictive_values(mu, var, full_cov=False, Y_metadata=meta)
    mu_gpy, var_gpy = gpy_mn.predictive_values(mu, var.copy(), full_cov=False, Y_metadata=meta)
    np.testing.assert_allclose(mu_gpc, mu_gpy, rtol=1e-12)
    np.testing.assert_allclose(var_gpc, var_gpy.reshape(var_gpc.shape), rtol=1e-12)

    y_test = np.linspace(-0.5, 1.5, 6)[:, None]
    np.testing.assert_allclose(
        gpc_mn.log_predictive_density(y_test, mu, var, Y_metadata=meta),
        gpy_mn.log_predictive_density(y_test, mu, var, Y_metadata=meta),
        rtol=1e-10,
    )


def test_multioutput_likelihood_and_roundtrip():
    ml = gpc.likelihoods.MultioutputLikelihood(
        [gpc.likelihoods.Gaussian(0.1), gpc.likelihoods.Gaussian(0.4)]
    )
    assert isinstance(ml, gpc.likelihoods.MixedNoise)
    d = ml.to_dict()
    ml2 = gpc.likelihoods.from_dict(d)
    assert isinstance(ml2, gpc.likelihoods.MixedNoise)
    assert [l.variance for l in ml2.likelihoods_list] == [0.1, 0.4]


def test_mixed_noise_non_gaussian_logpdf():
    mn = gpc.likelihoods.MixedNoise(
        [gpc.likelihoods.Gaussian(0.25), gpc.likelihoods.Bernoulli(), gpc.likelihoods.Poisson()]
    )
    meta = {"output_index": np.array([0, 1, 2, 0, 2])}
    f = np.array([0.5, 0.3, 0.2, -0.4, 0.8])
    y = np.array([0.7, 1.0, 2.0, -0.1, 3.0])

    got = mn.logpdf(f, y, Y_metadata=meta)
    assert np.isclose(got[0], gpc.likelihoods.Gaussian(0.25).logpdf([0.5], [0.7])[0])
    assert np.isclose(got[1], gpc.likelihoods.Bernoulli().logpdf([0.3], [1.0])[0])
    assert np.isclose(got[2], gpc.likelihoods.Poisson().logpdf([0.2], [2.0])[0])
    assert np.isclose(got[3], gpc.likelihoods.Gaussian(0.25).logpdf([-0.4], [-0.1])[0])
    assert np.isclose(got[4], gpc.likelihoods.Poisson().logpdf([0.8], [3.0])[0])


def test_gp_coregionalized_regression_with_mixed_noise():
    rng = np.random.default_rng(0)
    X1 = np.linspace(0, 3, 12)[:, None]
    X2 = np.linspace(0, 3, 10)[:, None]
    Y1 = np.sin(X1) + 0.1 * rng.standard_normal((12, 1))
    Y2 = 0.5 * np.sin(X2) + 0.2 * rng.standard_normal((10, 1))

    mn = gpc.likelihoods.MixedNoise(
        [gpc.likelihoods.Gaussian(0.05), gpc.likelihoods.Gaussian(0.2)]
    )
    m = gpc.models.GPCoregionalizedRegression(
        [X1, X2], [Y1, Y2], kernel=gpc.kern.RBF(1), likelihood=mn
    )
    m.optimize(iters=30)
    mu, var = m.predict(np.hstack([X1[:3], np.zeros((3, 1))]))
    assert mu.shape == (3, 1)
    assert np.all(np.isfinite(mu))
    assert np.all(var > 0)
