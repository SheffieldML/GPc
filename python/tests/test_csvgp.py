"""CIP-002A Phase 5: thin gpc.models.CSvgp façade (uncollapsed SVGP)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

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


@pytest.mark.parametrize("kernel", ["rbf", "rbfard", "matern32", "mlp"])
def test_new_model_trains_like_reloaded_one(kernel, tmp_path: Path):
    # A parameter given its transform twice trains differently from a loaded one.
    rng = np.random.default_rng(0)
    X = rng.uniform(-2.0, 2.0, (40, 3))
    Y = np.sin(2.0 * X[:, :1]) + 0.3 * X[:, 1:2]
    m = gpc.models.CSvgp(X, Y, X[:8], kernel=kernel, beta=25.0)
    path = tmp_path / "new.model"
    m.save(str(path))
    m2 = gpc.models.CSvgp(X, Y, X[:8], kernel=kernel, beta=25.0)
    m2.load(str(path))
    for model in (m, m2):
        model.optimize(iters=30, batch_size=40, adam_lr=0.05, natgrad_gamma=0.5, seed=7)
    np.testing.assert_allclose(m2.elbo(), m.elbo(), rtol=1e-8)
    np.testing.assert_allclose(m2.predict(X)[0], m.predict(X)[0], rtol=1e-6, atol=1e-8)


def test_distinct_from_svgp_alias():
    # CIP-005C Wave 2: SVGP now wraps CSvgp (Hensman uncollapsed), not SparseGPRegression.
    assert gpc.models.CSvgp is not gpc.models.SVGP
    assert issubclass(gpc.models.SVGP, gpc.models.CSvgp)
    assert not issubclass(gpc.models.SVGP, gpc.models.SparseGPRegression)


@pytest.mark.parametrize("cls", [gpc.models.CSvgp, gpc.models.SVGP])
def test_natgrad_linalg_option(cls):
    X, Y, Z = _toy()
    assert cls(X, Y, Z).natgrad_linalg == "gram"
    m = cls(X, Y, Z, natgrad_linalg="lq")
    assert m.natgrad_linalg == "lq"
    m.natgrad_linalg = "gram"
    assert m.natgrad_linalg == "gram"
    with pytest.raises(Exception, match="'gram' .*'lq'"):
        m.natgrad_linalg = "qr"
    assert m.natgrad_linalg == "gram"
    with pytest.raises(Exception, match="'gram' .*'lq'"):
        cls(X, Y, Z, natgrad_linalg="qr")


def test_natgrad_linalg_lq_matches_gram():
    X, Y, Z = _toy()
    fits = {}
    for mode in ("gram", "lq"):
        m = gpc.models.CSvgp(X, Y, Z, beta=25.0, natgrad_linalg=mode)
        m.optimize(iters=5, adam_lr=0.01, natgrad_gamma=0.5, seed=7)
        fits[mode] = (m.elbo(), *m.predict(X))
    for gram, lq in zip(fits["gram"], fits["lq"]):
        np.testing.assert_allclose(lq, gram, rtol=1e-6, atol=1e-8)


def test_natgrad_linalg_reaches_the_step():
    # With very low noise the two factorisations round differently, so identical
    # results would mean the option is ignored. Accuracy is tested in testSvgp.
    X, Y, Z = _toy(n=200, m=15)
    mu = {}
    for mode in ("gram", "lq"):
        m = gpc.models.CSvgp(X, Y, Z, beta=1e8, natgrad_linalg=mode)
        m.optimize(iters=1, adam_lr=1e-6, natgrad_gamma=1.0, seed=7)
        mu[mode] = m.predict(X)[0]
        assert np.all(np.isfinite(mu[mode]))
    assert not np.array_equal(mu["gram"], mu["lq"])


def test_natgrad_linalg_save_load(tmp_path: Path):
    X, Y, Z = _toy()
    path = tmp_path / "csvgp_lq.model"
    gpc.models.CSvgp(X, Y, Z, natgrad_linalg="lq").save(str(path))
    m = gpc.models.CSvgp(X[:2], Y[:2], Z[:2])
    m.load(str(path))
    assert m.natgrad_linalg == "lq"


def _wave(n: int = 1500, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, 1))
    Y = np.sin(12 * X) + 0.2 * rng.standard_normal((n, 1))
    return X, Y - Y.mean()


@pytest.mark.parametrize("cls", [gpc.models.CSvgp, gpc.models.SVGP])
def test_start_defaults_leave_model_unchanged(cls):
    X, Y, Z = _toy()
    a, b = cls(X, Y, Z, beta=25.0), cls(X, Y, Z, beta=25.0, start="none", inducing_tol=0.0)
    for m in (a, b):
        m.optimize(iters=5, seed=1)
    assert a.elbo() == b.elbo()
    assert a.jitter_start == 1e-6 and a.num_inducing == Z.shape[0]


@pytest.mark.parametrize("start", ["variogram", "subset"])
@pytest.mark.parametrize("cls", [gpc.models.CSvgp, gpc.models.SVGP])
def test_start_estimates_noise_and_lengthscale(cls, start):
    X, Y = _wave()
    m = cls(X, Y, X[:20], start=start, subset_size=300)
    assert 0.02 < 1 / m.beta < 0.08  # truth 0.04
    assert 0.05 < m.lengthscale < 0.4


def test_inducing_tol_chooses_from_candidates():
    X, Y = _wave()
    m = gpc.models.CSvgp(X, Y, X, start="subset", subset_size=300, inducing_tol=1e-6)
    assert 5 < m.num_inducing < 40
    m.optimize(iters=300, batch_size=300, natgrad_gamma=0.1, natgrad_gamma_final=0.01, fix_inducing=True, seed=1)
    grid = np.linspace(0.05, 0.95, 50)[:, None]
    mu, _ = m.predict(grid)
    assert np.sqrt(np.mean((mu - (np.sin(12 * grid) - np.sin(12 * X).mean())) ** 2)) < 0.06


def test_warns_when_lengthscale_leaves_chosen_points_behind():
    X, Y = _wave()
    m = gpc.models.CSvgp(X, Y, X, start="variogram", inducing_tol=1e-6)
    m._chosen_at = 10 * m.lengthscale
    with pytest.warns(RuntimeWarning, match="lengthscale fell"):
        m.optimize(iters=1)


def test_natgrad_gamma_final_changes_training():
    X, Y, Z = _toy()
    elbo = []
    for final in (0.0, 0.01):
        m = gpc.models.CSvgp(X, Y, Z, beta=25.0)
        m.optimize(iters=20, natgrad_gamma=0.5, natgrad_gamma_final=final, seed=1)
        elbo.append(m.elbo())
    assert elbo[0] != elbo[1]


def test_start_options_are_checked():
    X, Y, Z = _toy()
    for bad in (dict(start="median"), dict(start="subset", subset_size=1), dict(inducing_tol=2.0), dict(jitter_start=0.0),
                dict(kernel="mlp", start="variogram"),
                dict(inducing="weightspace", inducing_tol=1e-6)):
        with pytest.raises(Exception):
            gpc.models.CSvgp(X, Y, Z, **bad)
    with pytest.raises(Exception, match="final step"):
        gpc.models.CSvgp(X, Y, Z).optimize(iters=2, natgrad_gamma=0.1, natgrad_gamma_final=0.5)


def test_jitter_start_save_load(tmp_path: Path):
    X, Y, Z = _toy()
    path = tmp_path / "jitter.model"
    gpc.models.CSvgp(X, Y, Z, jitter_start=1e-8).save(str(path))
    m = gpc.models.CSvgp(X[:2], Y[:2], Z[:2])
    m.load(str(path))
    assert m.jitter_start == 1e-8


def test_fix_inducing():
    X, Y, Z = _toy()
    m = gpc.models.CSvgp(X, Y, Z, beta=25.0)
    m.optimize(iters=5, fix_inducing=True, seed=1)
    np.testing.assert_array_equal(m.inducing_points, Z)
    m.optimize(iters=5, seed=1)
    assert not np.array_equal(m.inducing_points, Z)
