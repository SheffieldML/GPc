"""CIP-0049 Phase 4: deep-layer redundancy diagnostics (no moves)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_exp = _ROOT / "cip" / "cip0049" / "experiments" / "phase4_deep_diagnostics.py"
_spec = importlib.util.spec_from_file_location("cip0049_phase4", _exp)
_p4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p4)


def test_clean_deep_no_sustained_merge_trigger():
    """Natural 2-layer training should not keep the merge trigger hot."""
    rows = _p4.run_case("spgp1d_2L", seed=7, iters=120, check_every=40)
    assert any(r["step"] == 0 for r in rows)
    mid = [r for r in rows if r["step"] > 0]
    fires = sum(r["trigger"] for r in mid)
    assert fires == 0


def test_planted_deep_fires_at_init():
    m = _p4.build("spgp1d_2L_planted", seed=7)
    for ell in (0, 1):
        rep = m.layer_redundancy_report(
            ell, top_n=3, overlap_thresh=_p4.COLLAPSE_OVERLAP, cond_thresh=_p4.KAPPA_MAX
        )
        assert _p4.merge_trigger(rep["cond"], rep["max_overlap"])


def test_phase4_helpers_load_cases():
    X, y = _p4.load_xy("synth4d_2L", 13)
    assert X.shape[1] == 4 and y.shape[0] == X.shape[0]
    m = _p4.build("spgp1d_3L_ws_ws_pts", 13)
    assert list(m.layer_inducing_types) == ["weightspace", "weightspace", "points"]
    # points layer has no window report
    assert np.isfinite(m.elbo())
