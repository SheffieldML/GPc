"""CIP-0028: SparseGPRegression weight-space inducing smoke tests."""

from __future__ import annotations

import numpy as np
import pytest

import gpc


def _toy():
    rng = np.random.default_rng(3)
    X = np.linspace(-1.5, 1.5, 24)[:, None]
    Y = np.sin(2.0 * X) + 0.1 * np.cos(3.0 * X) + 0.05 * rng.normal(size=X.shape)
    Z = np.linspace(-1.2, 1.2, 8)[:, None]
    return X, Y, Z


def test_mlp_weightspace_construct_optimize_predict():
    X, Y, Z = _toy()
    m = gpc.SparseGPRegression(
        X, Y, Z, kernel="mlp", inducing="weightspace", window_width=0.55
    )
    assert m.kernel_type == "mlp"
    assert m.inducing_type == "weightspace"
    assert m.approx == "dtcvar"
    assert m.num_inducing == 8
    assert m.window_width == pytest.approx(0.55)
    paths = m.param_paths()
    assert any("mlp" in p for p in paths)
    # No Bias in weight-space compounds (CIP-0028 Phase 3)
    assert not any("bias." in p for p in paths)
    before = m.objective()
    assert np.isfinite(before)
    m.optimize(iters=20)
    after = m.objective()
    assert np.isfinite(after)
    assert after <= before + 1e-6
    mu, var = m.predict(X)
    assert mu.shape == Y.shape
    assert np.all(var >= 0.0)


def test_weightspace_rejects_rbf():
    X, Y, Z = _toy()
    with pytest.raises(gpc.GpcError, match="weightspace"):
        gpc.SparseGPRegression(X, Y, Z, kernel="rbf", inducing="weightspace")


def test_arccos_weightspace_smoke():
    X, Y, Z = _toy()
    m = gpc.SparseGPRegression(
        X, Y, Z, kernel="arccos", inducing="weightspace", arccos_order=0
    )
    assert m.inducing_type == "weightspace"
    assert np.isfinite(m.objective())
    mu, var = m.predict(X)
    assert mu.shape == Y.shape and np.all(var >= 0.0)


def test_unknown_inducing_raises():
    X, Y, Z = _toy()
    with pytest.raises(gpc.GpcError, match="inducing"):
        gpc.SparseGPRegression(X, Y, Z, inducing="greens")


def test_odd_parity_weightspace():
    X, Y, Z = _toy()
    m_plain = gpc.SparseGPRegression(
        X, Y, Z, kernel="mlp", inducing="weightspace", window_width=0.55
    )
    m_odd = gpc.SparseGPRegression(
        X, Y, Z, kernel="mlp", inducing="weightspace", window_width=0.55,
        odd_parity=True, learn_window_widths=True,
    )
    assert m_plain.odd_parity is False
    assert m_odd.odd_parity is True
    before = m_odd.objective()
    assert np.isfinite(before)
    m_odd.optimize(iters=30)
    after = m_odd.objective()
    assert np.isfinite(after) and after <= before + 1e-6
    mu, var = m_odd.predict(X)
    assert mu.shape == Y.shape and np.all(var >= 0.0)
    with pytest.raises(gpc.GpcError, match="weightspace"):
        gpc.SparseGPRegression(X, Y, Z, kernel="rbf", inducing="points", odd_parity=True)


def test_inducing_windows_and_redundancy_report():
    X, Y, Z = _toy()
    # Well-separated M=4, d=1 odd-parity model (no antipodal pairs).
    m = gpc.SparseGPRegression(
        X, Y, Z[:4], kernel="mlp", inducing="weightspace", window_width=0.55, odd_parity=True
    )
    W = m.inducing_windows()
    assert W.shape == (4, X.shape[1] + 2)
    rep = m.redundancy_report(top_n=3)
    assert set(rep.keys()) >= {"cond", "max_overlap", "pinned_count", "collapsed", "top_pairs"}
    assert rep["cond"] > 0.0 and np.isfinite(rep["cond"])
    assert len(rep["top_pairs"]) == 3
    assert rep["collapsed"] is False

    m_pts = gpc.SparseGPRegression(X, Y, Z, kernel="rbf", inducing="points")
    with pytest.raises(gpc.GpcError, match="weightspace"):
        m_pts.inducing_windows()
    with pytest.raises(gpc.GpcError, match="weightspace"):
        m_pts.redundancy_report()


def test_set_optimiser_roundtrip_cip0046():
    """CIP-0046 Phase 1 baseline: the optimise() driver is selectable and validated."""
    rng = np.random.default_rng(0)
    X = np.linspace(-2.0, 2.0, 40)[:, None]
    Y = np.sin(1.5 * X) + 0.05 * rng.normal(size=X.shape)
    m = gpc.SparseGPRegression(X, Y, X[:6].copy(), kernel="mlp", approx="dtcvar",
                               inducing="weightspace")
    assert m.get_optimiser() == "scg"  # GPc default, unchanged
    m.set_optimiser("lbfgs")
    assert m.get_optimiser() == "quasinew"
    m.optimize(iters=5)
    assert np.isfinite(m.objective())
    with pytest.raises(Exception):
        m.set_optimiser("no_such_driver")
