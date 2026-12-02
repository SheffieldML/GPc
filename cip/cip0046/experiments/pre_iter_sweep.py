#!/usr/bin/env python3
"""CIP-0046 Phase 1: where does the no-move arm stall? Sweep the pre-move iteration count.

The Table 1 stall (no-move stays at NLL 9.14) depends on the pre-move state, which the
prototype did not record. This sweep varies the number of pre-iterations, with the
same 140-step no-move continuation and the same settings as ``table1_baseline.py``
(L-BFGS, odd windows, trained widths, seeds 7, 13, 29), and records the state at each
pre-move point and after the continuation. A stall shows as no-move NLL close to the
pre-move NLL with the conditioning still high.

Run from the repo root::

    PYTHONPATH=python python/.venv/bin/python cip/cip0046/experiments/pre_iter_sweep.py
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cip0046_baseline", HERE / "table1_baseline.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

PRE_GRID = (10, 20, 40, 60, 100, 150, 200, 300)
POST_ITERS = 140
CASE = "spgp1d_clean"
OPTIMISER = "lbfgs"


def main():
    out = HERE / "pre_iter_sweep.csv"
    rows = []
    for pre in PRE_GRID:
        for seed in _base.SEEDS:
            for r in _base.run(CASE, seed, OPTIMISER, pre, POST_ITERS):
                if r["phase"] in ("pre_move", "no_move"):
                    r["pre_iters"] = pre
                    rows.append(r)

    fields = ["pre_iters", "seed", "phase", "iter", "train_nll", "train_rmse", "cond",
              "max_overlap", "pinned_count", "merge_trigger"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} rows to {out}")
    print(f"{'pre':>5}  {'pre NLL':>9}{'pre cond':>11}{'pre ov':>8}  "
          f"{'no-move NLL':>12}{'no-move cond':>14}{'stalled':>9}")
    for pre in PRE_GRID:
        pre_rows = [r for r in rows if r["pre_iters"] == pre and r["phase"] == "pre_move"]
        nm_rows = [r for r in rows if r["pre_iters"] == pre and r["phase"] == "no_move"]
        # Per seed: change in NLL over the continuation (stall = improvement under 0.5 nats).
        stalls = [
            (float(p["train_nll"]) - float(n["train_nll"])) < 0.5
            for p, n in zip(pre_rows, nm_rows)
        ]
        print(f"{pre:>5}  {np.median([float(r['train_nll']) for r in pre_rows]):>9.2f}"
              f"{np.median([float(r['cond']) for r in pre_rows]):>11.3g}"
              f"{np.median([float(r['max_overlap']) for r in pre_rows]):>8.3f}  "
              f"{np.median([float(r['train_nll']) for r in nm_rows]):>12.2f}"
              f"{np.median([float(r['cond']) for r in nm_rows]):>14.3g}"
              f"{sum(stalls)}/{len(stalls):>7}")


if __name__ == "__main__":
    main()
