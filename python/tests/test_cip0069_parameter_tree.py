"""CIP-0069 Phase 1: parameter trees hold every value, in the units each name states."""

from __future__ import annotations

import numpy as np
import pytest

import gpc

X = np.linspace(0.1, 5.0, 30)[:, None]
Y = np.sin(X)
Z = X[::6]


def _names(tree):
    return [leaf.name for leaf in tree.leaves]


KERNELS = {
    "RBF": dict(variance=1.3, lengthscale=0.8),
    "ExpQuad": dict(variance=1.3, lengthscale=0.8),
    "Exponential": dict(variance=1.3, lengthscale=0.8),
    "OU": dict(variance=1.3, lengthscale=0.8),
    "Matern32": dict(variance=1.3, lengthscale=0.8),
    "Matern52": dict(variance=1.3, lengthscale=0.8),
    "RatQuad": dict(variance=1.3, lengthscale=0.8, power=1.7),
    "Cosine": dict(variance=1.3, lengthscale=0.8),
    "StdPeriodic": dict(variance=1.3, lengthscale=0.8, period=2.2),
    "MLP": dict(variance=1.3, weight_variance=1.4, bias_variance=0.6),
    "Bias": dict(variance=1.3),
    "White": dict(variance=1.3),
    "Brownian": dict(variance=1.3),
    "sde_RBF": dict(variance=1.3, lengthscale=0.8),
    "sde_Exponential": dict(variance=1.3, lengthscale=0.8),
    "sde_Matern32": dict(variance=1.3, lengthscale=0.8),
    "sde_RatQuad": dict(variance=1.3, lengthscale=0.8, power=1.7),
}


@pytest.mark.parametrize("name", KERNELS)
def test_leaf_values_are_the_constructor_values(name):
    values = KERNELS[name]
    kernel = getattr(gpc.kern, name)(1, **values)
    for k, suffix in ((kernel, ""), (kernel + gpc.kern.White(1, 0.1), ".")):
        tree = k.parameter_tree()
        for parameter, value in values.items():
            leaf = next(lf for lf in tree.leaves if ("." + lf.name).endswith("." + parameter))
            np.testing.assert_allclose(leaf.values, [value], rtol=1e-12)
        # The optimiser vector covers every leaf and maps back to the same values.
        assert tree.flatten().size == tree.size
        restored = tree.unflatten(tree.flatten())
        for leaf in tree.leaves:
            np.testing.assert_allclose(restored[leaf.name], leaf.values, rtol=1e-12)


@pytest.mark.parametrize("name", [n for n in KERNELS if n != "sde_RatQuad"])
def test_leaves_match_gpy(name):
    GPy = pytest.importorskip("GPy")
    theirs = getattr(GPy.kern, name)(1, **KERNELS[name])
    if not hasattr(theirs, "parameter_tree"):
        pytest.skip("needs GPy 1.20")
    ours = getattr(gpc.kern, name)(1, **KERNELS[name]).parameter_tree()
    expected = {lf.name.split(".")[-1]: lf.values.ravel() for lf in theirs.parameter_tree.leaves}
    assert set(_names(ours)) == set(expected)
    for leaf in ours.leaves:
        np.testing.assert_allclose(leaf.values, expected[leaf.name], rtol=1e-12)


def test_dense_model_tree():
    m = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1, variance=1.3, lengthscale=0.8))
    m.set_by_path("likelihood.variance", 0.2)
    tree = m.parameter_tree()
    assert _names(tree) == ["rbf.lengthscale", "rbf.variance", "likelihood.variance"]
    for path in m.param_paths():
        assert tree[path] == pytest.approx(m.get_by_path(path), rel=1e-12)
    assert tree["Gaussian_noise.variance"] == pytest.approx(0.2)
    assert tree.rbf.children[0].name == "rbf.lengthscale"
    assert np.array_equal(tree.flatten(), m.opt_params())


def test_model_tree_shows_fixes_ties_bounds_and_priors():
    k = gpc.kern.RBF(1, 1.3, 0.8) + gpc.kern.RBF(1, 1.0, 2.0)
    m = gpc.GPRegression(X, Y, kernel=k)
    m.fix("rbf.variance")
    m.constrain_bounded("rbf.lengthscale", 0.1, 3.0)
    m.set_prior("rbf_1.lengthscale", "gamma", 2.0, 3.0)
    leaves = {leaf.name: leaf for leaf in m.parameter_tree().leaves}
    assert [n for n, leaf in leaves.items() if leaf.fixed.any()] == ["rbf.variance"]
    kind, bounds = leaves["rbf.lengthscale"].transforms[0][0].split(":")
    assert kind == "bounded"
    np.testing.assert_allclose([float(b) for b in bounds.split(",")], [0.1, 3.0])
    assert leaves["rbf_1.lengthscale"].priors[0][0] == "gamma"

    m = gpc.GPRegression(X, Y, kernel=k)
    m.tie("rbf.lengthscale", "rbf_1.lengthscale")
    tree = m.parameter_tree()
    assert dict(tree.aliases) == {"rbf_1.lengthscale": "rbf.lengthscale"}
    assert tree.size == tree.flatten().size + 1
    assert np.array_equal(tree.flatten(), m.opt_params())


@pytest.mark.parametrize("inducing_fixed", [True, False])
def test_sparse_model_tree(inducing_fixed):
    m = gpc.SparseGPRegression(
        X, Y, Z, kernel=gpc.kern.RBF(1, 1.3, 0.8), inducing_fixed=inducing_fixed
    )
    m.set_by_path("beta", 4.0)
    tree = m.parameter_tree()
    assert _names(tree) == [
        "inducing_inputs", "rbf.lengthscale", "rbf.variance", "likelihood.variance"
    ]
    np.testing.assert_allclose(tree["inducing_inputs"], Z)
    assert tree["rbf.lengthscale"] == pytest.approx(0.8)
    assert tree["likelihood.variance"] == pytest.approx(0.25)  # stored as beta
    assert tree.leaves[0].fixed.all() == inducing_fixed
    assert np.array_equal(tree.flatten(), m.opt_params())


def test_inducing_inputs_are_in_c_order():
    X2 = np.column_stack([X[:, 0], np.cos(X[:, 0])])
    m = gpc.SparseGPRegression(X2, Y, X2[::6], kernel=gpc.kern.RBF(2))
    np.testing.assert_allclose(m.parameter_tree()["inducing_inputs"], X2[::6])


def test_window_leaves():
    m = gpc.SparseGPRegression(
        X, Y, Z, kernel="mlp", inducing="weightspace", learn_window_widths=True
    )
    tree = m.parameter_tree()
    assert tree["inducing_inputs"].shape == (len(Z), 3)
    assert tree["inducing.window_width"].shape == (len(Z),)
    assert tree.size == m.opt_params().size
    hermite = gpc.SparseGPRegression(X, Y, Z, kernel="mlp", inducing="hermite").parameter_tree()
    assert not any("inducing" in name for name in _names(hermite))


def test_mean_function_leaves():
    X2 = np.column_stack([X[:, 0], np.cos(X[:, 0])])
    m = gpc.GPRegression(X2, Y, kernel=gpc.kern.RBF(2), mean_function=gpc.mappings.Linear(2, 1))
    mean = [leaf for leaf in m.parameter_tree().leaves if leaf.name.startswith("mean_function.")]
    assert [leaf.shape for leaf in mean] == [(2, 1)]
    assert m.parameter_tree().size == m.opt_params().size


@pytest.mark.parametrize("cls", [gpc.models.CSvgp, gpc.models.SVGP])
def test_svgp_tree(cls):
    m = cls(X, Y, Z, kernel="rbf", beta=5.0)
    tree = m.parameter_tree()
    assert _names(tree) == [
        "inducing_inputs", "rbf.lengthscale", "rbf.variance", "bias.variance",
        "likelihood.variance",
    ]
    np.testing.assert_allclose(tree["inducing_inputs"], Z)
    assert tree["likelihood.variance"] == pytest.approx(0.2)
    assert tree.flatten().size == tree.size
