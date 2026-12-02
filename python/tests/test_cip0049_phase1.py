"""CIP-0049 Phase 1: neutrality helpers on a tiny collapsed DTCVAR model."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import gpc

_ROOT = Path(__file__).resolve().parents[2]
_exp = _ROOT / "cip" / "cip0049" / "experiments" / "phase1_neutrality.py"
_spec = importlib.util.spec_from_file_location("cip0049_phase1", _exp)
_p1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p1)


def _tiny_model(seed: int = 7):
    rng = np.random.default_rng(seed)
    X = np.linspace(-1.5, 1.5, 30)[:, None]
    Y = np.sin(2.0 * X) + 0.05 * rng.normal(size=X.shape)
    Z = X[::5].copy()
    m = gpc.SparseGPRegression(
        X, Y, Z, kernel="mlp", approx="dtcvar", inducing="weightspace",
        learn_window_widths=True, odd_parity=True,
    )
    m.set_optimiser("lbfgs")
    return m, X, Y


def test_raw_snapshot_and_force_pairs():
    m, X, Y = _tiny_model()
    m.optimize(iters=5)
    snap = m.raw_opt_params()
    assert snap.ndim == 1 and snap.size == m.opt_num_params()
    rep = _p1.force_pairs(m)
    assert rep["top_pairs"], "force_pairs must expose at least one pair"
    rng = np.random.default_rng(0)
    assert _p1._p2.apply_move(m, "merge_respawn", rep, rng)
    m.set_raw_opt_params(snap)
    assert np.array_equal(m.raw_opt_params(), snap)


def test_test_nll_finite():
    m, X, Y = _tiny_model(13)
    m.optimize(iters=3)
    nll = _p1.test_nll(m, X, Y)
    assert np.isfinite(nll)
