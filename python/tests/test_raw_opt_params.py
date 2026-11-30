"""CIP-0046 (backlog 2026-11-30): bit-exact raw optimiser snapshot for sparse GPs.

``raw_opt_params`` / ``set_raw_opt_params`` store the untransformed state. The transformed
``opt_params`` round trip is not exactly invertible, so rollbacks must use the raw pair.
"""

from __future__ import annotations

import numpy as np
import pytest

import gpc


def _toy():
    rng = np.random.default_rng(5)
    X = np.linspace(-1.5, 1.5, 40)[:, None]
    Y = np.sin(2.0 * X) + 0.1 * np.cos(3.0 * X) + 0.05 * rng.normal(size=X.shape)
    Z = np.linspace(-1.2, 1.2, 6)[:, None]
    return X, Y, Z


def _model(X, Y, Z):
    return gpc.SparseGPRegression(
        X, Y, Z, kernel="mlp", approx="dtcvar", inducing="weightspace",
        learn_window_widths=True, odd_parity=True,
    )


def test_raw_roundtrip_is_bit_exact():
    X, Y, Z = _toy()
    m = _model(X, Y, Z)
    m.optimize(iters=10)
    r = m.raw_opt_params()
    f = m.objective()
    m.set_raw_opt_params(r)
    assert np.array_equal(m.raw_opt_params(), r)
    assert m.objective() == f


def test_raw_rollback_reproduces_control_path_exactly():
    """Three chunks with no detour must equal: chunk, control chunk, detour, restore, chunk."""
    X, Y, Z = _toy()
    ref = _model(X, Y, Z)
    for _ in range(3):
        ref.optimize(iters=10)

    m = _model(X, Y, Z)
    m.optimize(iters=10)
    snap = m.raw_opt_params()
    m.optimize(iters=10)                      # control chunk
    ctrl = m.raw_opt_params()
    m.set_raw_opt_params(snap)                # detour: move from the snapshot
    m.set_window_unit(0, np.ones(X.shape[1] + 1), 1.0, 0.5)
    m.optimize(iters=10)                      # moved chunk, to be discarded
    m.set_raw_opt_params(ctrl)                # rollback to the control path
    m.optimize(iters=10)

    assert np.array_equal(m.raw_opt_params(), ref.raw_opt_params())
    assert m.objective() == ref.objective()


def test_raw_set_rejects_wrong_length():
    X, Y, Z = _toy()
    m = _model(X, Y, Z)
    with pytest.raises(Exception):
        m.set_raw_opt_params(np.zeros(m.opt_num_params() + 1))
