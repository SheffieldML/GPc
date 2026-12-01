"""CIP-004E: Composable link functions and LogGaussian / Weibull / LogLogistic likelihoods.

Verifies all 8 link functions (0th..3rd derivatives) and all 3 scalar likelihoods
(logpdf, dlogpdf_df, d2logpdf_df2, d3logpdf_df3, including non-default links)
against GPy ``1.16.0rc2``.
"""

import numpy as np
import pytest

import gpc

GPy = pytest.importorskip("GPy")
from GPy.likelihoods.loggaussian import LogGaussian as GPyLogGaussian
from GPy.likelihoods.loglogistic import LogLogistic as GPyLogLogistic
from GPy.likelihoods.weibull import Weibull as GPyWeibull


@pytest.mark.parametrize(
    "name,gpc_link,gpy_link,fs",
    [
        (
            "Identity",
            gpc.likelihoods.link_functions.Identity(),
            GPy.likelihoods.link_functions.Identity(),
            np.array([-2.0, 0.0, 1.5]),
        ),
        (
            "Probit",
            gpc.likelihoods.link_functions.Probit(),
            GPy.likelihoods.link_functions.Probit(),
            np.array([-1.5, 0.0, 1.2]),
        ),
        (
            "ScaledProbit",
            gpc.likelihoods.link_functions.ScaledProbit(nu=2.5),
            GPy.likelihoods.link_functions.ScaledProbit(nu=2.5),
            np.array([-0.8, 0.0, 0.7]),
        ),
        (
            "Cloglog",
            gpc.likelihoods.link_functions.Cloglog(),
            GPy.likelihoods.link_functions.Cloglog(),
            np.array([-2.0, -0.3, 0.8]),
        ),
        (
            "Log",
            gpc.likelihoods.link_functions.Log(),
            GPy.likelihoods.link_functions.Log(),
            np.array([-1.5, 0.0, 1.5]),
        ),
        (
            "Log_ex_1",
            gpc.likelihoods.link_functions.Log_ex_1(),
            GPy.likelihoods.link_functions.Log_ex_1(),
            np.array([-2.0, 0.0, 2.5]),
        ),
        (
            "Reciprocal",
            gpc.likelihoods.link_functions.Reciprocal(),
            GPy.likelihoods.link_functions.Reciprocal(),
            np.array([0.5, 1.5, 3.0]),
        ),
    ],
)
def test_link_function_gpy_parity(name, gpc_link, gpy_link, fs):
    np.testing.assert_allclose(gpc_link.transf(fs), gpy_link.transf(fs), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gpc_link.dtransf_df(fs), gpy_link.dtransf_df(fs), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gpc_link.d2transf_df2(fs), gpy_link.d2transf_df2(fs), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gpc_link.d3transf_df3(fs), gpy_link.d3transf_df3(fs), rtol=1e-10, atol=1e-10)


def test_heaviside_link_parity():
    fs = np.array([-1.0, 0.0, 0.5, 2.0])
    gpc_l = gpc.likelihoods.link_functions.Heaviside()
    gpy_l = GPy.likelihoods.link_functions.Heaviside()
    np.testing.assert_allclose(gpc_l.transf(fs), gpy_l.transf(fs))
    with pytest.raises(Exception):
        gpc_l.dtransf_df(fs)


@pytest.mark.parametrize(
    "name,gpc_lik,gpy_lik,fs,ys",
    [
        (
            "LogGaussian",
            gpc.likelihoods.LogGaussian(sigma=0.7),
            GPyLogGaussian(sigma=0.7),
            np.array([-0.5, 0.2, 1.1]),
            np.array([0.6, 1.4, 3.2]),
        ),
        (
            "Weibull",
            gpc.likelihoods.Weibull(beta=1.8),
            GPyWeibull(beta=1.8),
            np.array([-0.4, 0.3, 1.0]),
            np.array([0.5, 1.2, 2.5]),
        ),
        (
            "Weibull+Log_ex_1",
            gpc.likelihoods.Weibull(gp_link=gpc.likelihoods.link_functions.Log_ex_1(), beta=1.5),
            GPyWeibull(gp_link=GPy.likelihoods.link_functions.Log_ex_1(), beta=1.5),
            np.array([-0.5, 0.4, 1.2]),
            np.array([0.7, 1.5, 2.8]),
        ),
        (
            "LogLogistic",
            gpc.likelihoods.LogLogistic(r=2.2),
            GPyLogLogistic(r=2.2),
            np.array([-0.3, 0.2, 0.9]),
            np.array([0.5, 1.3, 2.4]),
        ),
    ],
)
def test_likelihood_gpy_parity(name, gpc_lik, gpy_lik, fs, ys):
    np.testing.assert_allclose(gpc_lik.logpdf(fs, ys), gpy_lik.logpdf(fs, ys), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gpc_lik.dlogpdf_df(fs, ys), gpy_lik.dlogpdf_df(fs, ys), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gpc_lik.d2logpdf_df2(fs, ys), gpy_lik.d2logpdf_df2(fs, ys), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(gpc_lik.d3logpdf_df3(fs, ys), gpy_lik.d3logpdf_df3(fs, ys), rtol=1e-10, atol=1e-10)
