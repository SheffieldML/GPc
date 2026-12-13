"""CIP-005F Phase C: gpc.core.ParameterTree over C++ CParamNode / flattenParamTree."""

from __future__ import annotations

import numpy as np
import pytest

import gpc
from gpc.core import Leaf, Node, ParameterTree


def test_rbf_parameter_tree_flatten_roundtrip():
    k = gpc.kern.RBF(1, variance=1.5, lengthscale=0.4)
    tree = k.parameter_tree()
    assert isinstance(tree.root, Node)
    assert len(tree.leaves) >= 2
    names = [leaf.name for leaf in tree.leaves]
    assert any("variance" in n for n in names)
    assert any("lengthscale" in n or "inverseWidth" in n for n in names)
    vec = tree.flatten()
    assert vec.ndim == 1
    assert vec.size >= 2
    restored = tree.unflatten(vec)
    assert restored
    var_leaf = next(leaf for leaf in tree.leaves if leaf.name.endswith("variance") or leaf.name == "variance")
    np.testing.assert_allclose(restored[var_leaf.name], var_leaf.values, rtol=1e-6, atol=1e-6)
    for leaf in tree.leaves:
        assert leaf.transforms
        assert leaf.fixed.shape == (leaf.size,)


def test_compound_children_and_attribute_sugar():
    k = gpc.kern.RBF(1, variance=0.8, lengthscale=0.5) + gpc.kern.White(1, variance=0.1)
    tree = k.parameter_tree()
    child_names = [c.name for c in tree.root.children]
    assert "rbf" in child_names
    assert "white" in child_names
    rbf = tree.rbf
    assert isinstance(rbf, Node)
    vec = tree.flatten()
    restored = tree.unflatten(vec)
    white_var = next(n for n in restored if "white" in n and "variance" in n)
    np.testing.assert_allclose(restored[white_var], [0.1], rtol=1e-6, atol=1e-6)


def test_gp_regression_flatten_matches_opt_params():
    rng = np.random.default_rng(0)
    X = np.linspace(0.0, 1.0, 12)[:, None]
    Y = np.sin(2 * np.pi * X) + 0.05 * rng.standard_normal((12, 1))
    k = gpc.kern.RBF(1)
    m = gpc.models.GPRegression(X, Y, kernel=k)
    tree = m.parameter_tree()
    opt = np.asarray(m.opt_params(), dtype=float).ravel()
    np.testing.assert_allclose(tree.flatten(), opt, rtol=0, atol=0)
    m.set_opt_params(opt)
    np.testing.assert_allclose(np.asarray(m.opt_params()).ravel(), opt, rtol=1e-10, atol=1e-10)
    assert gpc.ParameterTree is ParameterTree
    assert isinstance(tree["rbf.variance"] if _has_path(tree, "rbf.variance") else tree.leaves[0].values, np.ndarray)


def _has_path(tree: ParameterTree, path: str) -> bool:
    try:
        tree.get_by_path(path)
        return True
    except KeyError:
        return False


def test_optional_jax_pytree_roundtrip():
    jax = pytest.importorskip("jax")
    k = gpc.kern.RBF(1)
    tree = k.parameter_tree()
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    np.testing.assert_allclose(rebuilt.flatten(), tree.flatten())
