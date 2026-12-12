"""CIP-0053: elliptical slice sampling of dense GP latents from Python."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

import gpc


def _classify(n=8, inference="laplace"):
    X = np.linspace(0.0, 1.0, n)[:, None]
    Y = (X[:, 0] > 0.5).astype(float)[:, None]
    return gpc.models.GPClassification(X, Y, kernel=gpc.kern.RBF(1), inference=inference)


def test_dense_probit_samples_and_csv():
    m = _classify()
    res = gpc.inference.elliptical_slice(m, num_samples=40, burn_in=15, thin=2, seed=3)
    assert res.samples.shape == (40, 8)
    assert res.log_likelihood.shape == (40,)
    assert res.names == [f"f[{i}]" for i in range(8)]
    assert np.all(np.isfinite(res.samples))
    assert np.all(np.isfinite(res.log_likelihood))
    means = res.mean()
    assert set(means) == set(res.names)
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        res.to_csv(path)
        text = open(path).readline()
        assert text.startswith("iteration,log_likelihood,f[0]")
    finally:
        os.remove(path)


def test_same_seed_reproduces():
    a = gpc.inference.elliptical_slice(_classify(), num_samples=12, burn_in=4, seed=9)
    b = gpc.inference.elliptical_slice(_classify(), num_samples=12, burn_in=4, seed=9)
    assert np.array_equal(a.samples, b.samples)


def test_sparse_is_refused():
    X = np.linspace(0.0, 1.0, 6)[:, None]
    Y = np.sin(X)
    Z = X[:2].copy()
    sparse = gpc.models.SparseGPRegression(X, Y, Z)
    with pytest.raises(gpc.GpcError, match="FTC"):
        gpc.inference.elliptical_slice(sparse, num_samples=2, burn_in=0)


def test_svgp_alias_is_refused():
    # CIP-005C Wave 2: SVGP now wraps CSvgp (Hensman uncollapsed, no ESS).
    # Like CSvgp/DeepGP it raises TypeError (no elliptical_slice method).
    X = np.linspace(0.0, 1.0, 6)[:, None]
    Y = np.sin(X)
    Z = X[:2].copy()
    svgp = gpc.models.SVGP(X, Y, Z)
    with pytest.raises(TypeError):
        gpc.inference.elliptical_slice(svgp, num_samples=2, burn_in=0)


def test_csvgp_and_deepgp_have_no_method():
    X = np.linspace(0.0, 1.0, 6)[:, None]
    Y = np.sin(X)
    Z = X[:2].copy()
    csvgp = gpc.models.CSvgp(X, Y, Z)
    deep = gpc.models.DeepGP(X, Y, num_inducing=2, layers=2)
    for model in (csvgp, deep):
        with pytest.raises(TypeError, match="elliptical slice"):
            gpc.inference.elliptical_slice(model, num_samples=2, burn_in=0)
