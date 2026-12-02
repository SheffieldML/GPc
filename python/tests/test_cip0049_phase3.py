"""CIP-0049 Phase 3: merge-with-split geometry and whitened half transfer."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import gpc

_ROOT = Path(__file__).resolve().parents[2]  # repo root (…/GPc)
_exp = _ROOT / "cip" / "cip0049" / "experiments" / "phase3_merge_moves.py"
_spec = importlib.util.spec_from_file_location("cip0049_phase3", _exp)
_p3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p3)


def _ws_model(n: int = 40, m: int = 6, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = np.linspace(-1.5, 1.5, n)[:, None]
    Y = np.sin(2.0 * X) + 0.05 * rng.normal(size=X.shape)
    return gpc.models.DeepGP(
        X,
        Y,
        layers=1,
        hidden=1,
        num_inducing=m,
        kernel="mlp",
        inducing="weightspace",
        learn_window_widths=True,
    )


def test_merge_split_halves_geometry_and_whitened_transfer():
    m = _ws_model()
    m.optimize(iters=5, adam_lr=0.05, seed=7, batch_size=16)
    W0 = np.asarray(m.layer_inducing_windows(0))
    widths0 = np.asarray(m.layer_window_widths(0))
    # Force a clear parent and colliding pair in the report by planting a near-dup.
    d1 = W0.shape[1] - 1
    m.set_layer_window_unit(0, 1, W0[0, :d1], float(W0[0, -1]), float(widths0[0]))
    rep = m.layer_redundancy_report(0, top_n=5, overlap_thresh=0.5, cond_thresh=1.0)
    assert rep["top_pairs"], "planted near-duplicate should appear in top_pairs"

    c = _p3.colliding_unit(rep)
    assert c is not None
    others = [k for k in range(W0.shape[0]) if k != c]
    w = max(others, key=lambda k: (float(widths0[k]), -k))
    parent_dir = np.asarray(m.layer_inducing_windows(0))[w, :d1].copy()
    parent_a = float(np.asarray(m.layer_inducing_windows(0))[w, -1])
    parent_s = float(np.asarray(m.layer_window_widths(0))[w])
    parent_mean = float(np.asarray(m.layer_q_mean(0))[w, 0])

    assert _p3.apply_merge_split(m, rep)

    W1 = np.asarray(m.layer_inducing_windows(0))
    widths1 = np.asarray(m.layer_window_widths(0))
    s_half = parent_s / np.sqrt(2.0)
    assert widths1[c] == pytest.approx(np.clip(s_half, _p3.S_MIN, _p3.S_MAX), rel=0, abs=1e-12)
    assert widths1[w] == pytest.approx(np.clip(s_half, _p3.S_MIN, _p3.S_MAX), rel=0, abs=1e-12)
    assert np.allclose(W1[c, :d1], parent_dir)
    assert np.allclose(W1[w, :d1], parent_dir)
    assert W1[c, -1] == pytest.approx(max(parent_a + _p3.SPLIT_OFFSET * parent_s, _p3.A_MIN + 1e-6))
    assert W1[w, -1] == pytest.approx(max(parent_a - _p3.SPLIT_OFFSET * parent_s, _p3.A_MIN + 1e-6))
    # Halves keep finite positive marginal variance after whitened copy/scale.
    Sc = np.asarray(m.layer_q_cov(0, 0))
    assert Sc[c, c] > 0.0 and Sc[w, w] > 0.0
    assert np.isfinite(parent_mean)


def test_merge_respawn_resets_colliding_unit():
    m = _ws_model(seed=13)
    W0 = np.asarray(m.layer_inducing_windows(0))
    widths0 = np.asarray(m.layer_window_widths(0))
    d1 = W0.shape[1] - 1
    m.set_layer_window_unit(0, 1, W0[0, :d1], float(W0[0, -1]), float(widths0[0]))
    before = np.asarray(m.layer_inducing_windows(0)).copy()
    rep = m.layer_redundancy_report(0, top_n=5, overlap_thresh=0.5, cond_thresh=1.0)
    c = _p3.colliding_unit(rep)
    rng = np.random.default_rng(0)
    assert _p3.apply_merge_respawn(m, rep, rng)
    W1 = np.asarray(m.layer_inducing_windows(0))
    # Colliding unit's direction changes under respawn.
    assert not np.allclose(W1[c, :d1], before[c, :d1])
