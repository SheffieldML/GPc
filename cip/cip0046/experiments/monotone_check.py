#!/usr/bin/env python3
"""CIP-0046 check: is the collapsed DTCVAR objective monotone in the window set?

Titsias / DTCVAR: adding an inducing unit at fixed hyperparameters should not raise the
NLL (the bound can only tighten). This script adds one unit at many random placements to a
pre-phase model, with no re-optimisation, and records dNLL = NLL_after - NLL_before.
Under the bound every dNLL should be <= 0 (up to roundoff). Positive values mean either the
objective is not the Titsias bound for these windows, or K_uu is losing positive
definiteness (jitter) at the new placement.

Run from the worktree root::

    PYTHONPATH=python python/.venv/bin/python cip/cip0046/experiments/monotone_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase3_grow as g  # noqa: E402  (also installs the synth_d{D}_M{M} case names)
import phase2_merge as p  # noqa: E402

N_PLACE = 200


def place_unit(old, case: str, seed: int, dir_new, a_new: float, s_new: float):
    """M+1 model: old units and kernel/beta copied exactly; new unit at (dir_new, a_new, s_new)."""
    W = old.inducing_windows()
    M, dd = W.shape
    v_old = old.raw_opt_params()
    tail_old = v_old[M * dd + M:]
    new = g.construct(case, seed, M + 1)
    new.set_window_unit(M, dir_new, a_new, s_new)
    v_new = new.raw_opt_params()
    for c in range(dd):
        v_new[c * (M + 1): c * (M + 1) + M] = v_old[c * M: c * M + M]
    v_new[dd * (M + 1): dd * (M + 1) + M] = v_old[dd * M: dd * M + M]
    v_new[dd * (M + 1) + (M + 1):] = tail_old
    new.set_raw_opt_params(v_new)
    return new


def main():
    rng = np.random.default_rng(0)
    rows = []
    for case, seed in [("synth_4d_clean", 7), ("synth_4d_clean", 13),
                       ("synth_d4_M4_clean", 7), ("synth_d4_M4_clean", 13)]:
        model, t_grow, _ = g.pre_phase(case, seed, rep=None)
        W = model.inducing_windows()
        M, dd = W.shape
        d1 = dd - 1
        f0 = float(model.objective())
        norms = np.linalg.norm(W[:, :d1], axis=1)
        dvals, conds, maxovs = [], [], []
        for _ in range(N_PLACE):
            u = rng.normal(size=d1)
            dir_new = u / np.linalg.norm(u) * float(np.mean(norms))
            a_new = float(rng.uniform(p.A_MIN + 1e-3, 1.0))
            s_new = float(rng.uniform(p.S_MIN, p.S_MAX))
            new = place_unit(model, case, seed, dir_new, a_new, s_new)
            dvals.append(float(new.objective()) - f0)
            rep = new.redundancy_report(top_n=1, overlap_thresh=0.98, cond_thresh=1e5)
            conds.append(rep["cond"])
            maxovs.append(rep["max_overlap"])
        dv = np.array(dvals)
        rows.append((case, seed, M, f0, dv))
        print(f"{case} seed={seed} M={M} NLL0={f0:.3f}")
        print(f"  dNLL: min={dv.min():+.3e} median={np.median(dv):+.3e} max={dv.max():+.3e}"
              f"  frac>0={np.mean(dv > 1e-8):.3f}")
        print(f"  K_uu cond after: median={np.median(conds):.3g} max={np.max(conds):.3g}"
              f"  max overlap median={np.median(maxovs):.3f}")
        worst = int(np.argmax(dv))
        print(f"  worst placement dNLL={dv[worst]:+.3e} with cond={conds[worst]:.3g}"
              f" maxov={maxovs[worst]:.3f}")
        # Grow moves through grow_model (which also edits the parent unit for the splits).
        for arm in ("grow_random", "grow_struct", "grow_angle30"):
            dd_arm = []
            for k in range(8):
                r = np.random.default_rng(100_000 * seed + k + 7)
                new = g.grow_model(model, case, seed, arm, r)
                dd_arm.append(float(new.objective()) - f0)
            dd_arm = np.array(dd_arm)
            print(f"  {arm:<13} dNLL over 8 draws: min={dd_arm.min():+.3f}"
                  f" median={np.median(dd_arm):+.3f} max={dd_arm.max():+.3f}")


if __name__ == "__main__":
    main()
