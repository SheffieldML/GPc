#!/usr/bin/env python3
"""CIP-0046 Phase 2c: merge then add a random unit, against merge_respawn and no_move.

``merge_random`` removes the colliding unit and places one new unit with a uniformly random
direction (no coverage selection), keeping the removed unit's offset and the median width of
the others. ``merge_respawn`` is the same move except that the direction is the least covered
of ``N_CAND`` random candidates. The paired replicate design of phase2_merge is reused: every
arm shares the same ``REPS`` jittered starts per seed.

Run from the worktree root::

    PYTHONPATH=python python/.venv/bin/python cip/cip0046/experiments/phase2_random_add.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase2_merge as p  # noqa: E402

ARMS = ("no_move", "merge_respawn", "merge_random")


def main():
    out = HERE / "phase2_random_add.csv"
    rows = []
    for case in p.CASES:
        for arm in ARMS:
            for seed in p.SEEDS:
                for rep in range(p.REPS):
                    r, _ = p.run_arm(case, seed, arm, rep=rep)
                    for row in r:
                        row["rep"] = rep
                    rows.extend(r)
    fields = ["case", "arm", "seed", "rep", "phase", "iter", "train_nll", "cond",
              "max_overlap", "triggers", "attempts", "accepts"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")

    final = {(r["case"], r["arm"], r["seed"], r["rep"]): r for r in rows if r["phase"] == "final"}
    print(f"{'case':<24}{'arm':<15}{'median NLL':>11}{'paired diff vs no_move':>24}"
          f"{'better':>9}{'att/acc':>9}{'median cond':>13}")
    for case in p.CASES:
        base = {k: v["train_nll"] for k, v in final.items() if k[0] == case and k[1] == "no_move"}
        for arm in ARMS:
            keys = [(case, arm, s, rep) for s in p.SEEDS for rep in range(p.REPS)]
            vals = np.array([final[k]["train_nll"] for k in keys])
            diffs = np.array([final[k]["train_nll"] - base[(k[0], "no_move", k[2], k[3])]
                              for k in keys])
            att = sum(final[k]["attempts"] for k in keys)
            acc = sum(final[k]["accepts"] for k in keys)
            conds = np.array([final[k]["cond"] for k in keys], dtype=float)
            better = int(np.sum(diffs < 0))
            print(f"{case:<24}{arm:<15}{np.median(vals):>11.2f}"
                  f"{np.median(diffs):>+12.2f} (mean {np.mean(diffs):+.2f})"
                  f"{f'{better}/{len(keys)}':>9}{f'{att}/{acc}':>9}{np.median(conds):>13.3g}")


if __name__ == "__main__":
    main()
