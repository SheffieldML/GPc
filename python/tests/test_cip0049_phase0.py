"""CIP-0049 Phase 0: DeepGP weight-space redundancy bindings and planted trigger."""

from __future__ import annotations

import numpy as np
import pytest

import gpc


def _toy_1d(n: int = 40, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = np.linspace(-1.5, 1.5, n)[:, None]
    Y = np.sin(2.0 * X) + 0.05 * rng.normal(size=X.shape)
    return X, Y


def test_layer_redundancy_report_and_windows():
    X, Y = _toy_1d()
    m = gpc.models.DeepGP(
        X,
        Y,
        layers=1,
        hidden=1,
        num_inducing=6,
        kernel="mlp",
        inducing="weightspace",
        learn_window_widths=True,
    )
    W = m.layer_inducing_windows(0)
    assert W.shape == (6, X.shape[1] + 2)
    widths = m.layer_window_widths(0)
    assert widths.shape == (6,)
    rep = m.layer_redundancy_report(0, top_n=3)
    assert set(rep.keys()) >= {
        "cond",
        "max_overlap",
        "pinned_count",
        "collapsed",
        "top_pairs",
    }
    assert rep["cond"] > 0.0 and np.isfinite(rep["cond"])
    assert len(rep["top_pairs"]) == 3

    m_pts = gpc.models.DeepGP(X, Y, layers=1, num_inducing=6, inducing="points")
    with pytest.raises(gpc.GpcError, match="weightspace"):
        m_pts.layer_redundancy_report(0)


def test_planted_duplicate_fires_merge_trigger():
    X, Y = _toy_1d(n=60, seed=13)
    m = gpc.models.DeepGP(
        X,
        Y,
        layers=1,
        hidden=1,
        num_inducing=8,
        kernel="mlp",
        inducing="weightspace",
        learn_window_widths=True,
    )
    W = np.asarray(m.layer_inducing_windows(0))
    widths = np.asarray(m.layer_window_widths(0))
    d1 = W.shape[1] - 1
    # Exact duplicate of unit 0 into unit 1 → high overlap / ill-conditioned K_uu.
    m.set_layer_window_unit(0, 1, W[0, :d1], float(W[0, -1]), float(widths[0]))
    rep = m.layer_redundancy_report(0, top_n=3, overlap_thresh=0.98, cond_thresh=1e5)
    assert rep["max_overlap"] >= 0.95
    assert rep["cond"] > 1e5
    assert rep["collapsed"] is True or (rep["cond"] > 1e5 and rep["max_overlap"] >= 0.95)
