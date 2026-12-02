"""CIP-0049 Phase 2: bit-exact optimizer snapshot / deferred-acceptance restore."""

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


def test_optimizer_snapshot_roundtrip_bitexact():
    m = _ws_model()
    m.optimize(iters=15, adam_lr=0.05, seed=7)
    snap = m.optimizer_snapshot()
    elbo0 = m.elbo()
    # Detour: more steps change state.
    m.optimize(iters=10, adam_lr=0.05, seed=7)
    assert m.optimizer_steps == 25
    m.restore_optimizer_snapshot(snap)
    snap2 = m.optimizer_snapshot()
    assert np.array_equal(snap["raw_params"], snap2["raw_params"])
    assert np.array_equal(snap["adam_m"], snap2["adam_m"])
    assert np.array_equal(snap["adam_v"], snap2["adam_v"])
    assert snap["adam_step"] == snap2["adam_step"]
    assert list(snap["schedule_order"]) == list(snap2["schedule_order"])
    assert snap["schedule_cursor"] == snap2["schedule_cursor"]
    assert snap["rng_state"] == snap2["rng_state"]
    # ELBO is recomputed through BLAS; allow platform roundoff on manylinux.
    assert m.elbo() == pytest.approx(elbo0, rel=0.0, abs=1e-9)
    assert m.optimizer_steps == 15


def test_forced_reject_matches_no_move_chunk():
    """Deferred-acceptance rollback reproduces the no-move trajectory (restoration gate)."""
    chunk = 20

    def run_no_move():
        m = _ws_model(seed=13)
        m.optimize(iters=30, adam_lr=0.05, seed=13)
        objs = []
        for _ in range(3):
            m.optimize(iters=chunk, adam_lr=0.05, seed=13)
            objs.append(m.elbo())
        return objs, m.optimizer_snapshot()

    def run_forced_reject():
        m = _ws_model(seed=13)
        m.optimize(iters=30, adam_lr=0.05, seed=13)
        objs = []
        for _ in range(3):
            snap = m.optimizer_snapshot()
            # Control chunk.
            m.optimize(iters=chunk, adam_lr=0.05, seed=13)
            ctrl = m.optimizer_snapshot()
            ctrl_elbo = m.elbo()
            # Moved detour from the pre-chunk snapshot, then always reject.
            m.restore_optimizer_snapshot(snap)
            W = np.asarray(m.layer_inducing_windows(0))
            widths = np.asarray(m.layer_window_widths(0))
            d1 = W.shape[1] - 1
            m.set_layer_window_unit(0, 1, W[0, :d1], float(W[0, -1]), float(widths[0]))
            m.optimize(iters=chunk, adam_lr=0.05, seed=13)
            m.restore_optimizer_snapshot(ctrl)
            # Snapshot restore is bit-exact; recomputed ELBO may differ by BLAS ulps.
            assert m.elbo() == pytest.approx(ctrl_elbo, rel=0.0, abs=1e-9)
            objs.append(m.elbo())
        return objs, m.optimizer_snapshot()

    objs_a, snap_a = run_no_move()
    objs_b, snap_b = run_forced_reject()
    # Primary restoration gate: optimiser state matches bit for bit.
    assert np.array_equal(snap_a["raw_params"], snap_b["raw_params"])
    assert np.array_equal(snap_a["adam_m"], snap_b["adam_m"])
    assert np.array_equal(snap_a["adam_v"], snap_b["adam_v"])
    assert snap_a["adam_step"] == snap_b["adam_step"]
    assert snap_a["rng_state"] == snap_b["rng_state"]
    assert snap_a["schedule_cursor"] == snap_b["schedule_cursor"]
    assert list(snap_a["schedule_order"]) == list(snap_b["schedule_order"])
    # Derived ELBO trajectories: manylinux OpenBLAS can accumulate ~1e-9 drift
    # across independent runs even when the restored state matches exactly.
    assert objs_a == pytest.approx(objs_b, rel=0.0, abs=1e-7)


def test_chunked_optimize_advances_schedule():
    """Two chunked calls with a warm Adam must not replay the same batches."""
    m = _ws_model()
    m.optimize(iters=8, adam_lr=0.05, seed=3)
    snap1 = m.optimizer_snapshot()
    m.optimize(iters=8, adam_lr=0.05, seed=3)
    snap2 = m.optimizer_snapshot()
    assert snap1["adam_step"] == 8
    assert snap2["adam_step"] == 16
    # Schedule cursor / rng must have moved (not a fresh reseed of the first chunk).
    assert (
        snap1["rng_state"] != snap2["rng_state"]
        or snap1["schedule_cursor"] != snap2["schedule_cursor"]
    )


def test_snapshot_before_optimize_raises():
    m = _ws_model()
    with pytest.raises(gpc.GpcError, match="warm Adam"):
        m.optimizer_snapshot()
