"""CIP-0049 Phase 5: grow-once preserves existing windows and adds a prior unit."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

import gpc

_ROOT = Path(__file__).resolve().parents[2]
_exp = _ROOT / "cip" / "cip0049" / "experiments" / "phase5_grow.py"
_spec = importlib.util.spec_from_file_location("cip0049_phase5", _exp)
_p5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p5)


def test_grow_once_adds_unit_and_keeps_parents():
    rng = np.random.default_rng(7)
    X = np.linspace(-1.5, 1.5, 40)[:, None]
    Y = np.sin(2.0 * X) + 0.05 * rng.normal(size=X.shape)
    m = _p5.make_model(X, Y, M=5, seed=7)
    m.optimize(iters=5, **_p5.opt_kw(7))
    W0 = np.asarray(m.layer_inducing_windows(0)).copy()
    grown = _p5.grow_once(m, X, Y, np.random.default_rng(0))
    W1 = np.asarray(grown.layer_inducing_windows(0))
    assert W1.shape[0] == W0.shape[0] + 1
    assert np.allclose(W1[: W0.shape[0]], W0, rtol=0, atol=1e-12)
    # New unit has finite predictive contribution after a short step.
    mu, var = grown.predict(X)
    assert np.all(np.isfinite(mu)) and np.all(np.asarray(var) > 0)


def test_heldout_nll_finite():
    rng = np.random.default_rng(13)
    X = np.linspace(-1, 1, 30)[:, None]
    Y = np.sin(X) + 0.1 * rng.normal(size=X.shape)
    m = gpc.models.DeepGP(
        X, Y, layers=1, hidden=1, num_inducing=4, kernel="mlp",
        inducing="weightspace", learn_window_widths=True,
    )
    m.optimize(iters=3, adam_lr=0.05, batch_size=-1, seed=13)
    assert np.isfinite(_p5.heldout_nll(m, X, Y))
