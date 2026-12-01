"""CIP-004D: Expanded priors (gpc.priors) and bounded parameter constraints.

Verifies every prior family in ``gpc.priors`` against GPy ``1.16.0rc2``
(``lnpdf`` and ``lnpdf_grad``), plus ``constrain_bounded``, MAP optimisation
with priors/bounds, and HMC sampling with new priors and bounded transforms.
"""

import numpy as np
import pytest

import gpc

GPy = pytest.importorskip("GPy")


@pytest.mark.parametrize(
    "name,gpc_prior,gpy_prior,xs",
    [
        (
            "Gaussian",
            gpc.priors.Gaussian(1.5, 0.8),
            GPy.priors.Gaussian(1.5, 0.8),
            np.array([-1.2, 0.0, 1.5, 3.7]),
        ),
        (
            "Gamma",
            gpc.priors.Gamma(2.5, 1.3),
            GPy.priors.Gamma(2.5, 1.3),
            np.array([0.2, 1.0, 2.5, 5.0]),
        ),
        (
            "Gamma.from_EV",
            gpc.priors.Gamma.from_EV(2.0, 0.5),
            GPy.priors.Gamma.from_EV(2.0, 0.5),
            np.array([0.5, 1.5, 3.0]),
        ),
        (
            "LogGaussian",
            gpc.priors.LogGaussian(0.3, 0.7),
            GPy.priors.LogGaussian(0.3, 0.7),
            np.array([0.1, 1.0, 2.7, 6.0]),
        ),
        (
            "HalfT",
            gpc.priors.HalfT(1.4, 3.5),
            GPy.priors.HalfT(1.4, 3.5),
            np.array([0.1, 0.8, 2.2, 5.0]),
        ),
        (
            "InverseGamma",
            gpc.priors.InverseGamma(3.0, 2.0),
            GPy.priors.InverseGamma(3.0, 2.0),
            np.array([0.2, 1.0, 3.5]),
        ),
        (
            "Uniform",
            gpc.priors.Uniform(-1.5, 4.5),
            GPy.priors.Uniform(-1.5, 4.5),
            np.array([-2.0, -1.5, 0.0, 4.5, 5.0]),
        ),
        (
            "Exponential",
            gpc.priors.Exponential(1.7),
            GPy.priors.Exponential(1.7),
            np.array([0.1, 1.0, 3.0]),
        ),
        (
            "StudentT",
            gpc.priors.StudentT(0.5, 1.2, 4.0),
            GPy.priors.StudentT(0.5, 1.2, 4.0),
            np.array([-2.0, 0.5, 1.8, 4.0]),
        ),
    ],
)
def test_scalar_prior_gpy_parity(name, gpc_prior, gpy_prior, xs):
    got_lp = gpc_prior.lnpdf(xs)
    ref_lp = np.asarray(gpy_prior.lnpdf(xs), dtype=float)
    np.testing.assert_allclose(got_lp, ref_lp, rtol=1e-10, atol=1e-10)

    got_g = gpc_prior.lnpdf_grad(xs)
    ref_g = np.asarray(gpy_prior.lnpdf_grad(xs), dtype=float)
    np.testing.assert_allclose(got_g, ref_g, rtol=1e-10, atol=1e-10)


def test_multivariate_gaussian_gpy_parity():
    from scipy.stats import multivariate_normal

    mu = np.array([0.5, -1.0, 2.0])
    A = np.array([[1.2, 0.3, -0.1], [0.0, 0.9, 0.2], [0.0, 0.0, 1.1]])
    var = A @ A.T + 0.1 * np.eye(3)
    x = np.array([0.2, -0.4, 2.5])

    p_gpc = gpc.priors.MultivariateGaussian(mu, var)
    p_gpy = GPy.priors.MultivariateGaussian(mu, var)

    # Note: GPy 1.16.0rc2's MultivariateGaussian.lnpdf broadcasts constant to (D, D);
    # compare lnpdf against exact scipy.stats.multivariate_normal and grad against GPy.
    assert np.isclose(
        p_gpc.lnpdf(x), float(multivariate_normal.logpdf(x, mu, var)), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(p_gpc.lnpdf_grad(x), p_gpy.lnpdf_grad(x), rtol=1e-10, atol=1e-10)


def test_constrain_bounded_optimisation():
    rng = np.random.default_rng(42)
    X = np.linspace(0, 4, 20)[:, None]
    Y = np.sin(X) + 0.1 * rng.standard_normal((20, 1))

    m = gpc.models.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
    m.constrain_bounded("rbf.lengthscale", 0.5, 1.2)
    m.constrain_bounded("rbf.variance", 0.2, 2.0)
    m.constrain_bounded("likelihood.variance", 1e-3, 0.2)
    m.optimize(iters=50)

    ls = m.get_by_path("rbf.lengthscale")
    var = m.get_by_path("rbf.variance")
    nvar = m.get_by_path("likelihood.variance")
    assert 0.5 < ls < 1.2
    assert 0.2 < var < 2.0
    assert 1e-3 < nvar < 0.2


def test_model_set_prior_and_hmc_with_new_priors():
    rng = np.random.default_rng(7)
    X = np.linspace(0, 3, 15)[:, None]
    Y = np.sin(X) + 0.1 * rng.standard_normal((15, 1))

    m = gpc.models.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
    m.set_prior("rbf.lengthscale", gpc.priors.LogGaussian(0.0, 0.5))
    gpc.inference.set_prior(m, "rbf.variance", gpc.priors.HalfT(1.5, 3.0))
    m.set_prior("likelihood.variance", gpc.priors.InverseGamma(2.0, 0.5))

    m.optimize(iters=20)
    res = gpc.inference.hmc(m, num_samples=20, burn_in=10, num_leapfrog=3, seed=1)
    assert res.samples.shape == (20, 3)
    assert np.all(np.isfinite(res.samples))
    assert np.all(np.isfinite(res.log_posterior))


def test_bounded_transform_hmc():
    rng = np.random.default_rng(11)
    X = np.linspace(0, 3, 15)[:, None]
    Y = np.sin(X) + 0.1 * rng.standard_normal((15, 1))

    m = gpc.models.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
    m.constrain_bounded("rbf.lengthscale", 0.3, 3.0)
    m.set_prior("rbf.lengthscale", gpc.priors.Uniform(0.3, 3.0))
    m.set_prior("rbf.variance", gpc.priors.Exponential(1.0))
    m.set_prior("likelihood.variance", gpc.priors.StudentT(0.1, 0.5, 3.0))

    res = gpc.inference.hmc(m, num_samples=20, burn_in=10, num_leapfrog=3, seed=2)
    assert res.samples.shape == (20, 3)
    assert np.all(np.isfinite(res.samples))
