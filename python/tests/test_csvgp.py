"""CIP-002A Phase 5: thin gpc.models.CSvgp façade (uncollapsed SVGP)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import gpc


def _toy(n: int = 20, m: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = np.linspace(-2.0, 2.0, n)[:, None]
    Y = np.sin(1.5 * X) + 0.05 * rng.normal(size=X.shape)
    idx = np.linspace(0, n - 1, m).astype(int)
    Z = X[idx].copy()
    return X, Y, Z


def test_construct_elbo_and_optimize():
    X, Y, Z = _toy()
    m = gpc.models.CSvgp(X, Y, Z, kernel="rbf", beta=25.0)
    assert m.n == X.shape[0]
    assert m.num_inducing == Z.shape[0]
    assert m.kernel_type == "rbf"
    before = m.elbo()
    assert np.isfinite(before)
    m.optimize(iters=20, batch_size=X.shape[0], adam_lr=0.05, natgrad_gamma=0.5, seed=7)
    after = m.elbo()
    assert np.isfinite(after)
    assert after >= before - 1.0
    mu, var = m.predict(X)
    assert mu.shape == Y.shape
    assert np.all(np.isfinite(mu))
    assert np.all(var > 0.0)


def test_save_load_roundtrip(tmp_path: Path):
    X, Y, Z = _toy(n=16, m=5)
    m = gpc.models.CSvgp(X, Y, Z, kernel="rbf", beta=40.0)
    m.optimize(iters=15, batch_size=X.shape[0], adam_lr=0.08, natgrad_gamma=1.0, seed=3)
    elbo0 = m.elbo()
    beta0 = m.beta
    path = tmp_path / "csvgp.model"
    m.save(str(path))
    m2 = gpc.models.CSvgp(X[:2], Y[:2], Z[:2], kernel="rbf", beta=1.0)
    m2.load(str(path))
    assert abs(m2.elbo() - elbo0) < 1e-8
    assert abs(m2.beta - beta0) < 1e-12
    assert m2.n == X.shape[0]
    assert m2.num_inducing == Z.shape[0]


def test_distinct_from_svgp_alias():
    # CIP-005C Wave 2: SVGP now wraps CSvgp (Hensman uncollapsed), not SparseGPRegression.
    assert gpc.models.CSvgp is not gpc.models.SVGP
    assert issubclass(gpc.models.SVGP, gpc.models.CSvgp)
    assert not issubclass(gpc.models.SVGP, gpc.models.SparseGPRegression)
