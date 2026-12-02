"""CIP-0049 Phase 2: bit-exact optimizer snapshot / deferred-acceptance restore.

The restoration gate is checked on a single model: snapshot → detour → restore
must reproduce the control snapshot bit for bit. Do not compare ELBOs or two
independent runs — those pick up OpenBLAS / manylinux noise that is unrelated
to whether the snapshot round-trips.
"""

from __future__ import annotations

import numpy as np
import pytest

import gpc


def _toy(n: int = 40, seed: int = 7):
    rng = np.random.default_rng(seed)
    X = np.linspace(-1.5, 1.5, n)[:, None]
    Y = np.sin(2.0 * X) + 0.05 * rng.normal(size=X.shape)
    return X, Y


def _ws_model(seed: int = 7):
    X, Y = _toy(seed=seed)
    return gpc.models.DeepGP(
        X,
        Y,
        layers=1,
        hidden=1,
        num_inducing=6,
        kernel="mlp",
        inducing="weightspace",
        learn_window_widths=True,
    )


def _assert_snap_equal(a: dict, b: dict) -> None:
    assert np.array_equal(a["raw_params"], b["raw_params"])
    assert np.array_equal(a["adam_m"], b["adam_m"])
    assert np.array_equal(a["adam_v"], b["adam_v"])
    assert a["adam_step"] == b["adam_step"]
    assert a["rng_state"] == b["rng_state"]
    assert a["schedule_cursor"] == b["schedule_cursor"]
    assert list(a["schedule_order"]) == list(b["schedule_order"])
    assert a["n_data"] == b["n_data"]


def test_optimizer_snapshot_roundtrip_bitexact():
    m = _ws_model()
    m.optimize(iters=15, adam_lr=0.05, seed=7)
    snap = m.optimizer_snapshot()
    m.optimize(iters=10, adam_lr=0.05, seed=7)
    assert m.optimizer_steps == 25
    m.restore_optimizer_snapshot(snap)
    _assert_snap_equal(m.optimizer_snapshot(), snap)
    assert m.optimizer_steps == 15


def test_forced_reject_restore_is_bitexact():
    """Deferred-acceptance rollback restores the control snapshot bit for bit."""
    chunk = 20
    m = _ws_model(seed=13)
    m.optimize(iters=30, adam_lr=0.05, seed=13)
    for _ in range(3):
        snap = m.optimizer_snapshot()
        # Control chunk.
        m.optimize(iters=chunk, adam_lr=0.05, seed=13)
        ctrl = m.optimizer_snapshot()
        # Moved detour from the pre-chunk snapshot, then always reject.
        m.restore_optimizer_snapshot(snap)
        W = np.asarray(m.layer_inducing_windows(0))
        widths = np.asarray(m.layer_window_widths(0))
        d1 = W.shape[1] - 1
        m.set_layer_window_unit(0, 1, W[0, :d1], float(W[0, -1]), float(widths[0]))
        m.optimize(iters=chunk, adam_lr=0.05, seed=13)
        m.restore_optimizer_snapshot(ctrl)
        _assert_snap_equal(m.optimizer_snapshot(), ctrl)


def test_chunked_optimize_advances_schedule():
    """Two chunked calls with a warm Adam must not replay the same batches."""
    m = _ws_model()
    m.optimize(iters=8, adam_lr=0.05, seed=3)
    snap1 = m.optimizer_snapshot()
    m.optimize(iters=8, adam_lr=0.05, seed=3)
    snap2 = m.optimizer_snapshot()
    assert snap1["adam_step"] == 8
    assert snap2["adam_step"] == 16
    assert (
        snap1["rng_state"] != snap2["rng_state"]
        or snap1["schedule_cursor"] != snap2["schedule_cursor"]
    )


def test_snapshot_before_optimize_raises():
    m = _ws_model()
    with pytest.raises(gpc.GpcError, match="warm Adam"):
        m.optimizer_snapshot()
