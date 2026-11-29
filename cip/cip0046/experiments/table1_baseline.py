#!/usr/bin/env python3
"""CIP-0046 Phase 1 baseline: the ``no_move`` arm of Table 1, reproducible from committed code.

One-layer MLP kernel, collapsed DTCVAR, odd-parity weight-space windows, trained
windows (learn_window_widths=True). Each run:

  1. ``PRE_ITERS`` optimiser iterations from the fixed weight-space initialisation,
  2. ``POST_ITERS`` further iterations with no move (the matched control for every
     move comparison in CIP-0046).

Optimisers: ``lbfgs`` is primary (the optimiser of the CIP-0046 prototype). ``scg``
(the GPc default) is run as a comparison arm. Seeds 7, 13, 29 select the data
split (and, for synthetic data, the generator); the weight-space window
initialisation is deterministic in M and d, so seeds do not change it.

Cases: ``spgp1d_clean`` (M=12, d=1) and ``synth_4d_clean`` (M=16, d=4). The
planted-duplicate cases of Table 1 need a way to set the window matrix from
Python; they are left to Phase 2 (see CIP-0046, Implementation Status).

Run from the repo root (PY set to the venv with numpy)::

    PYTHONPATH=python python/.venv/bin/python cip/cip0046/experiments/table1_baseline.py
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

import gpc  # noqa: E402

SEEDS = (7, 13, 29)
PRE_ITERS = 60
POST_ITERS = 140
OPTIMISERS = ("lbfgs", "scg")
KAPPA_MAX = 1e5
TAU_MERGE = 0.95
COLLAPSE_OVERLAP = 0.98

# Dataset loaders are shared with CIP-0045's Table 1 script (same splits and standardisation).
_t1_spec = importlib.util.spec_from_file_location(
    "cip0045_table1", REPO_ROOT / "cip" / "cip0045" / "experiments" / "reproduce_table1.py"
)
_t1 = importlib.util.module_from_spec(_t1_spec)
_t1_spec.loader.exec_module(_t1)


def make_case(name: str, seed: int):
    if name == "spgp1d_clean":
        return 12, _t1.load_spgp1d(seed)
    if name == "synth_4d_clean":
        return 16, _t1.make_synth(4, seed)
    raise ValueError(name)


CASES = ("spgp1d_clean", "synth_4d_clean")


def state(model, X_tr, y_tr, it: int, phase: str):
    rep = model.redundancy_report(top_n=3, overlap_thresh=COLLAPSE_OVERLAP,
                                  cond_thresh=KAPPA_MAX)
    mu, _ = model.predict(X_tr)
    rmse = float(np.sqrt(np.mean((mu - y_tr) ** 2)))
    return {
        "phase": phase,
        "iter": it,
        "train_nll": float(model.objective()),
        "train_rmse": rmse,
        "cond": rep["cond"],
        "max_overlap": rep["max_overlap"],
        "pinned_count": rep["pinned_count"],
        "merge_trigger": int(rep["cond"] > KAPPA_MAX and rep["max_overlap"] >= TAU_MERGE),
    }


def run(case: str, seed: int, optimiser: str, pre_iters: int, post_iters: int):
    M, (X_tr, y_tr, X_te, y_te) = make_case(case, seed)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_tr), size=M, replace=False)  # Z: only sets M and the seed-free init
    model = gpc.SparseGPRegression(
        X_tr, y_tr, X_tr[idx].copy(),
        kernel="mlp", approx="dtcvar", inducing="weightspace",
        learn_window_widths=True, odd_parity=True,
    )
    model.set_optimiser(optimiser)
    rows = [dict(case=case, seed=seed, optimiser=optimiser, M=M,
                 **state(model, X_tr, y_tr, 0, "init"))]
    model.optimize(iters=pre_iters)
    rows.append(dict(case=case, seed=seed, optimiser=optimiser, M=M,
                     **state(model, X_tr, y_tr, pre_iters, "pre_move")))
    model.optimize(iters=post_iters)
    rows.append(dict(case=case, seed=seed, optimiser=optimiser, M=M,
                     **state(model, X_tr, y_tr, pre_iters + post_iters, "no_move")))
    mu, var = model.predict(X_te)
    var = np.maximum(var, 1e-12)
    test_nll = float(0.5 * np.mean(np.log(2.0 * np.pi * var) + ((y_te - mu) ** 2) / var))
    rows[-1]["test_nll"] = test_nll
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-iters", type=int, default=PRE_ITERS)
    ap.add_argument("--post-iters", type=int, default=POST_ITERS)
    ap.add_argument("--out", default=str(Path(__file__).with_name("table1_baseline.csv")))
    args = ap.parse_args()

    rows = []
    for case in CASES:
        for opt in OPTIMISERS:
            for seed in SEEDS:
                rows.extend(run(case, seed, opt, args.pre_iters, args.post_iters))

    fields = ["case", "optimiser", "seed", "M", "phase", "iter", "train_nll", "train_rmse",
              "cond", "max_overlap", "pinned_count", "merge_trigger", "test_nll"]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} rows to {args.out}  (pre={args.pre_iters}, post={args.post_iters})")
    print(f"{'case':<16}{'opt':<7}{'phase':<10}{'median NLL':>12}{'median RMSE':>13}"
          f"{'median cond':>13}{'median ov':>11}")
    for case in CASES:
        for opt in OPTIMISERS:
            for phase in ("pre_move", "no_move"):
                sub = [r for r in rows if r["case"] == case and r["optimiser"] == opt
                       and r["phase"] == phase]
                print(f"{case:<16}{opt:<7}{phase:<10}"
                      f"{np.median([r['train_nll'] for r in sub]):>12.2f}"
                      f"{np.median([r['train_rmse'] for r in sub]):>13.4f}"
                      f"{np.median([r['cond'] for r in sub]):>13.3g}"
                      f"{np.median([r['max_overlap'] for r in sub]):>11.3f}")


if __name__ == "__main__":
    main()
