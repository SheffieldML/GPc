"""CIP-0070: RatQuad, MLP and Poly are GPy's kernels, for the same arguments."""

from __future__ import annotations

import numpy as np
import pytest

import gpc

X = np.linspace(0.1, 4.0, 9)[:, None]
X2 = np.column_stack([X[:, 0], np.cos(X[:, 0])])


def _ratquad(X, variance, lengthscale, power):
    r2 = ((X[:, None] - X[None]) ** 2).sum(-1) / lengthscale**2
    return variance * (1 + r2 / 2) ** -power


def _mlp(X, variance, weight_variance, bias_variance):
    inner = weight_variance * X @ X.T + bias_variance
    d = np.sqrt(np.diag(inner) + 1)
    return variance * 2 / np.pi * np.arcsin(inner / np.outer(d, d))


def _poly(X, variance, scale, bias, order):
    return variance * (scale * X @ X.T + bias) ** order


CASES = [
    ("RatQuad", _ratquad, dict(variance=1.3, lengthscale=0.8, power=2.7)),
    ("MLP", _mlp, dict(variance=1.3, weight_variance=1.4, bias_variance=0.6)),
    ("Poly", _poly, dict(variance=1.3, scale=0.7, bias=0.4, order=3.0)),
    ("Poly", _poly, dict(variance=1.3, scale=0.7, bias=4.0, order=2.5)),
]
IDS = ["RatQuad", "MLP", "Poly", "Poly-2.5"]


@pytest.mark.parametrize("inputs", [X, X2], ids=["1d", "2d"])
@pytest.mark.parametrize("name, formula, params", CASES, ids=IDS)
def test_covariance(name, formula, params, inputs):
    kernel = getattr(gpc.kern, name)(inputs.shape[1], **params)
    np.testing.assert_allclose(kernel.K(inputs), formula(inputs, **params), rtol=1e-10)


def test_sde_ratquad_covariance():
    params = dict(variance=1.3, lengthscale=0.8, power=2.7)
    np.testing.assert_allclose(
        gpc.kern.sde_RatQuad(1, **params).K(X), _ratquad(X, **params), rtol=1e-10
    )


@pytest.mark.parametrize("name", ["RatQuad", "MLP", "Poly"])
def test_defaults_and_values_match_gpy(name):
    GPy = pytest.importorskip("GPy")
    for kwargs in ({}, next(c[2] for c in CASES if c[0] == name)):
        ours = getattr(gpc.kern, name)(2, **kwargs)
        theirs = getattr(GPy.kern, name)(2, **kwargs)
        np.testing.assert_allclose(ours.K(X2), theirs.K(X2), rtol=1e-8)


@pytest.mark.parametrize("ard", [False, True])
@pytest.mark.parametrize("name", ["RatQuad", "MLP", "Poly"])
def test_gradients(name, ard):
    m = gpc.GPRegression(X2, np.sin(X), kernel=getattr(gpc.kern, name)(2, ARD=ard))
    assert m.checkgrad()


def test_mlp_variance_by_name_is_gpys():
    m = gpc.GPRegression(X, np.sin(X), kernel=gpc.kern.MLP(1, variance=1.3))
    assert m.get_by_path("mlp.variance") == pytest.approx(1.3, rel=1e-12)
    assert m.parameter_tree()["mlp.variance"] == pytest.approx(1.3, rel=1e-12)

    m.constrain_bounded("mlp.variance", 0.5, 2.0)
    leaf = next(lf for lf in m.parameter_tree().leaves if lf.name == "mlp.variance")
    bounds = [float(b) for b in leaf.transforms[0][0].split(":")[1].split(",")]
    np.testing.assert_allclose(bounds, [0.5, 2.0])
    assert m.get_by_path("mlp.variance") == pytest.approx(1.3, rel=1e-12)


def test_mlp_variance_prior_is_on_gpys_variance():
    def penalty(variance):
        kernel = gpc.kern.MLP(1, variance=variance)
        plain = gpc.GPRegression(X, np.sin(X), kernel=kernel)
        prior = gpc.GPRegression(X, np.sin(X), kernel=kernel)
        prior.set_prior("mlp.variance", "gamma", 3.0, 2.0)
        assert prior.checkgrad()
        labels = {lf.name: lf.priors for lf in prior.parameter_tree().leaves}
        assert labels["mlp.variance"][0][0] == "gamma"
        return prior.objective() - plain.objective()

    # -log Gamma(3, rate 2) up to a constant.
    a, b = 0.8, 1.9
    expected = -(2 * np.log(a) - 2 * a) + (2 * np.log(b) - 2 * b)
    assert penalty(a) - penalty(b) == pytest.approx(expected, rel=1e-8)


def test_ratquad_lengthscale_is_independent_of_power():
    m = gpc.GPRegression(X, np.sin(X), kernel=gpc.kern.RatQuad(1, 1.3, 0.8, 2.0))
    m.fix("RatQuad.lengthscale")
    m.set_by_path("RatQuad.power", 5.0)
    assert m.get_by_path("RatQuad.lengthscale") == pytest.approx(0.8, rel=1e-12)


def test_poly_names():
    tree = gpc.kern.Poly(1).parameter_tree()
    assert {leaf.name for leaf in tree.leaves} == {"variance", "scale", "bias"}
    m = gpc.GPRegression(X, np.sin(X), kernel=gpc.kern.Poly(1, scale=0.7, bias=0.4))
    assert m.get_by_path("poly.weight_variance") == pytest.approx(0.7)  # stored names still work
    assert m.get_by_path("poly.bias_variance") == pytest.approx(0.4)
    with pytest.raises(ValueError):
        gpc.kern.Poly(1, order=0.5)
    with pytest.raises(TypeError):
        gpc.kern.Poly(1, degree=2)


WRAPPERS = {
    "Symmetric": lambda k: gpc.kern.Symmetric(k, np.array([[-1.0]])),
    "DiffKern": lambda k: gpc.kern.DiffKern(k, 0),
    "SplitKern": lambda k: gpc.kern.SplitKern(k, np.array([[1.5]])),
    "DEtime": lambda k: gpc.kern.DEtime(k, 1, 1.5),
    "IndependentOutputs": lambda k: gpc.kern.IndependentOutputs([k, gpc.kern.Bias(1)]),
    "Hierarchical": lambda k: gpc.kern.Hierarchical([k, gpc.kern.Bias(1)]),
    "MultioutputKern": lambda k: gpc.kern.MultioutputKern([k, gpc.kern.Bias(1)]),
}


@pytest.mark.parametrize("wrapper", WRAPPERS)
def test_wrapped_kernels_report_their_own_units(wrapper):
    mlp = WRAPPERS[wrapper](gpc.kern.MLP(1, variance=1.3)).parameter_tree()
    assert mlp["variance"] == pytest.approx(1.3, rel=1e-12)
    exp = WRAPPERS[wrapper](gpc.kern.Exponential(1, lengthscale=0.8)).parameter_tree()
    assert exp["lengthscale"] == pytest.approx(0.8, rel=1e-12)
