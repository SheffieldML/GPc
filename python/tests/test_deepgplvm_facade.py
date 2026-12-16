"""CIP-0065: DeepGPLVM Python façade smoke tests."""

from __future__ import annotations

import numpy as np
import pytest

import gpc


def _toy_views(n: int = 12, d0: int = 2, d1: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    shared = np.sin(t)[:, None]
    y0 = np.hstack([shared, 0.3 * np.cos(t)[:, None]]) + 0.05 * rng.normal(size=(n, d0))
    y1 = np.hstack([shared, 0.4 * np.sin(2 * t)[:, None]]) + 0.05 * rng.normal(size=(n, d1))
    return [y0, y1]


def test_deepgplvm_elbo_and_staged():
    Ys = _toy_views()
    m = gpc.models.DeepGPLVM(
        Ys,
        q_leaf=2,
        q_parent=1,
        num_inducing_leaf=5,
        num_inducing_parent=5,
        leaf_kernel="rbf",
        parent_kernel="rbf",
        ard=False,
    )
    L0 = m.elbo()
    assert np.isfinite(L0)
    m.optimize_staged(iters_leaf=5, iters_parent=5, iters_joint=0)
    L1 = m.elbo()
    assert np.isfinite(L1)
    assert m.leaf_latent_mean().shape == (Ys[0].shape[0], 2)
    assert m.parent_latent_mean().shape == (Ys[0].shape[0], 1)
    assert m.approx == "deepgplvm"


def test_deepgplvm_requires_two_views():
    Y = _toy_views()[0]
    with pytest.raises(Exception):
        gpc.models.DeepGPLVM([Y], q_leaf=2, q_parent=1, num_inducing_leaf=4, num_inducing_parent=4)
