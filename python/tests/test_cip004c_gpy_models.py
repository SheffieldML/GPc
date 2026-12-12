"""CIP-004C: Tests for optimize_restarts and GPy-aligned model aliases."""

import numpy as np
import pytest

import gpc


def _gpy():
    return pytest.importorskip("GPy")


def test_optimize_restarts_improves_and_restores_best():
    rng = np.random.default_rng(501)
    X = np.linspace(0.0, 4.0, 20)[:, None]
    Y = np.sin(X) + 0.1 * rng.standard_normal((20, 1))

    m1 = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
    m1.optimize(iters=30)
    single_obj = m1.objective()

    m2 = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
    runs = m2.optimize_restarts(num_restarts=4, verbose=False, seed=42, iters=30)
    assert len(runs) == 4
    assert all(r["status"] == "ok" for r in runs)
    best_run_obj = min(r["objective"] for r in runs)
    assert m2.objective() == pytest.approx(best_run_obj, rel=1e-10, abs=1e-10)
    assert m2.objective() <= single_obj + 1e-6


def test_optimize_restarts_robust_handles_failures():
    X = np.linspace(0.0, 2.0, 10)[:, None]
    Y = np.sin(X)
    m = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1))

    calls = {"n": 0}
    orig_opt = m.optimize

    def flaky_opt(**kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected failure")
        return orig_opt(**kwargs)

    m.optimize = flaky_opt  # type: ignore[method-assign]
    runs = m.optimize_restarts(num_restarts=3, robust=True, verbose=False, seed=7, iters=15)
    assert len(runs) == 3
    assert runs[1]["status"] == "failed"
    assert runs[0]["status"] == "ok" and runs[2]["status"] == "ok"

    # Without robust=True, failure propagates
    calls["n"] = 0
    with pytest.raises(RuntimeError, match="injected failure"):
        m.optimize_restarts(num_restarts=3, robust=False, verbose=False, seed=7, iters=15)


def test_svgp_alias_and_restarts():
    # CIP-005C Wave 2: SVGP now wraps CSvgp (Hensman uncollapsed, Adam + CVI).
    # optimize_restarts is SCG-based and not available; use optimize() (Adam).
    # For collapsed DTCVAR + optimize_restarts use SparseGPRegression.
    X = np.linspace(0.0, 3.0, 24)[:, None]
    Y = np.cos(X)
    Z = np.linspace(0.0, 3.0, 6)[:, None]
    m = gpc.models.SVGP(X, Y, Z, kernel="rbf", name="my_svgp")
    m.optimize(iters=20)
    mu, var = m.predict(X[:5])
    assert mu.shape == (5, 1)
    assert var.shape == (5, 1)
    assert "my_svgp" in str(m)


def test_sparse_gp_classification_alias():
    X = np.linspace(-2.0, 2.0, 20)[:, None]
    Y = (X > 0.0).astype(float)
    m = gpc.models.SparseGPClassification(X, Y, num_inducing=6)
    m.optimize(iters=15)
    prob, var = m.predict(np.array([[-1.5], [1.5]]))
    assert prob.shape == (2, 1)
    assert np.all((prob >= 0.0) & (prob <= 1.0))
    assert prob[1, 0] > prob[0, 0]
    assert "sparse_gp_classification" in str(m)


def test_gp_heteroscedastic_regression_matches_gpy():
    GPy = _gpy()
    X = np.array([[0.2], [0.9], [1.6], [2.4], [3.1]])
    Y = np.array([[0.3], [0.8], [0.1], [-0.5], [-0.2]])
    Xtest = np.array([[0.5], [1.2], [2.8]])
    het_vars = np.array([0.05, 0.2, 0.1, 0.3, 0.15])

    ref = GPy.models.GPHeteroscedasticRegression(
        X, Y, kernel=GPy.kern.RBF(1, variance=1.4, lengthscale=0.9)
    )
    ref.het_Gauss.variance[:] = het_vars[:, None]

    got = gpc.models.GPHeteroscedasticRegression(
        X,
        Y,
        kernel=gpc.kern.RBF(1, variance=1.4, lengthscale=0.9),
        noise_variances=het_vars,
    )

    np.testing.assert_allclose(-got.objective(), ref.log_likelihood(), rtol=1e-6, atol=1e-6)
    mu_got, var_got = got.predict_noiseless(Xtest)
    mu_ref, var_ref = ref.predict_noiseless(Xtest)
    np.testing.assert_allclose(mu_got, mu_ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(var_got, var_ref, rtol=1e-6, atol=1e-6)


def test_cip004c_exports():
    for name in ("SVGP", "SparseGPClassification", "GPHeteroscedasticRegression"):
        assert name in gpc.__all__
        assert name in gpc.models.__all__
        assert hasattr(gpc, name)
        assert hasattr(gpc.models, name)
        assert hasattr(getattr(gpc, name), "optimize_restarts")
