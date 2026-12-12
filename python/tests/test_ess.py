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


def test_softmax_multiclass_smoke():
    """CIP-005A: softmax CapPointDerivs ESS returns (S, N, C) samples."""
    n, k = 6, 3
    rng = np.random.default_rng(0)
    X = np.linspace(0.0, 1.0, n)[:, None]
    labels = rng.integers(0, k, size=n)
    m = gpc.models.GPRegression(
        X,
        labels[:, None].astype(float),
        kernel=gpc.kern.RBF(1),
        likelihood=gpc.likelihoods.Softmax(k, num_samples=32, seed=1),
        inference="laplace",
    )
    res = gpc.inference.elliptical_slice(m, num_samples=12, burn_in=4, thin=1, seed=5)
    assert res.samples.shape == (12, n, k)
    assert res.log_likelihood.shape == (12,)
    assert np.all(np.isfinite(res.samples))
    assert np.all(np.isfinite(res.log_likelihood))
    assert len(res.names) == n * k
    means = res.mean()
    assert set(means) == set(res.names)
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        res.to_csv(path)
        text = open(path).readline()
        assert text.startswith("iteration,log_likelihood,f[0,0]")
    finally:
        os.remove(path)


def test_robustmax_laplace_refused():
    """CIP-005A: robust-max lacks CapPointDerivs (no Laplace / ESS path)."""
    n, k = 5, 3
    X = np.linspace(0.0, 1.0, n)[:, None]
    labels = np.array([0, 1, 2, 0, 1], dtype=float)[:, None]
    # Dense GPRegression non-Gaussian path requires Laplace, which needs
    # CapPointDerivs; robust-max is refused at model construction (C++ ESS
    # refusal is covered in testEss).
    with pytest.raises(gpc.GpcError, match="capability|CapPointDerivs|does not provide"):
        gpc.models.GPRegression(
            X,
            labels,
            kernel=gpc.kern.RBF(1),
            likelihood=gpc.likelihoods.RobustMax(k),
            inference="laplace",
        )
