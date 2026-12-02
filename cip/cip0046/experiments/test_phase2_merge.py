"""CIP-0046 Phase 2 tests: trigger logic and rollback restoration.

Run from the repo root::

    PYTHONPATH=python python/.venv/bin/python -m pytest cip/cip0046/experiments/test_phase2_merge.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_merge as p  # noqa: E402


def test_merge_trigger_not_fired_at_overlap_084():
    # CIP-0046 trigger unit test: the forced merge at 0.842 was harmful (finding 4).
    assert not p.merge_trigger(cond=1e6, max_overlap=0.84)


def test_merge_trigger_fires_at_overlap_098_with_large_cond():
    assert p.merge_trigger(cond=1e6, max_overlap=0.98)


def test_merge_trigger_needs_both_conditions():
    assert not p.merge_trigger(cond=1e4, max_overlap=0.99)  # well conditioned
    assert not p.merge_trigger(cond=1e5, max_overlap=0.99)  # kappa must exceed kappa_max
    assert p.merge_trigger(cond=2e5, max_overlap=0.95)      # boundary overlap is inclusive


def test_rollback_restores_state_to_round_trip_precision():
    """Restoration is exact to roundoff in the parameters and small in the objective.

    The optimiser vector goes through a transform, so the round trip is not bitwise.
    The measured error is about 1e-15 in parameters and 1e-10 in objective; this test
    pins that bound so a regression in set_opt_params or the window-unit layout fails.
    """
    _, model, _ = p.build("spgp1d_clean", 7)
    model.optimize(iters=20)
    snap = model.opt_params()
    obj = model.objective()
    model.optimize(iters=20)  # move the state away from the snapshot
    model.set_opt_params(snap)
    assert np.max(np.abs(model.opt_params() - snap)) < 1e-12
    assert abs(model.objective() - obj) < 1e-8


def test_set_window_unit_writes_expected_row():
    _, model, _ = p.build("spgp1d_clean", 7)
    d1 = model.inducing_windows().shape[1] - 1
    direction = np.linspace(0.3, -0.7, d1)
    model.set_window_unit(2, direction, 0.4, 0.3)
    W = model.inducing_windows()
    np.testing.assert_allclose(W[2, :d1], direction, atol=1e-12)
    assert abs(W[2, -1] - 0.4) < 1e-12
    assert abs(p.width(model, 2) - 0.3) < 1e-12
