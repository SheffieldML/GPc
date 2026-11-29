#!/usr/bin/env python3
"""CIP-0046 Phase 0: K_uu redundancy diagnostics on deep GP weight-space layers.

No moves are made. Every ``CHECK_EVERY`` Adam steps we read each weight-space
layer's K_uu redundancy report (CIP-0045 Phase 2) and per-unit window widths,
and record the statistics the triggers in CIP-0046 use:

  merge trigger: cond > KAPPA_MAX and max_overlap >= TAU_MERGE
  grow trigger:  a unit with s > GROW_WIDTH while the objective plateaus over T
                 (the plateau is logged as d_objective; no tolerance is set here)

Run from the repo root after ``make -C python`` (PY set to the venv)::

    PYTHONPATH=python python/.venv/bin/python cip/cip0046/experiments/phase0_deep_diagnostics.py

Writes ``phase0_log.csv`` beside this file and prints a per-case summary.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

import gpc  # noqa: E402

KAPPA_MAX = 1e5
TAU_MERGE = 0.95
COLLAPSE_OVERLAP = 0.98  # CIP-0045 collapse flag threshold, logged only
GROW_WIDTH = 0.95  # CIP-0046 grow trigger: unit pinned near the width bound
CHECK_EVERY = 40  # proposed T in CIP-0046
ITERS = 400
ADAM_LR = 0.02
SEEDS = (7, 13, 29)


def make_sinc(rng: np.random.Generator):
    X = np.linspace(-2.0, 2.0, 80)[:, None]
    Y = np.sin(1.5 * X) + 0.05 * rng.normal(size=X.shape)
    cfg = dict(layers=2, hidden=1, num_inducing=8, kernel="mlp",
               inducing="weightspace", chi=0.5, beta=5.0, learn_window_width=True)
    return "deep_sinc_L2_M8", X, Y, cfg


def make_synth_4d(rng: np.random.Generator):
    N = 200
    X = rng.uniform(-1.0, 1.0, size=(N, 4))
    h = np.tanh(X @ rng.normal(size=(4, 4)))
    Y = np.sin(h @ rng.normal(size=(4, 1))) + 0.05 * rng.normal(size=(N, 1))
    cfg = dict(layers=3, hidden=4, num_inducing=16, kernel="mlp",
               inducing="weightspace", chi=0.5, beta=5.0, learn_window_width=True)
    return "deep_synth4d_L3_M16", X, Y, cfg


CASES = (make_sinc, make_synth_4d)


def layer_rows(model, case, seed, it, objective, d_objective):
    rows = []
    for ell in range(model.num_layers):
        rep = model.layer_redundancy_report(ell, top_n=3, overlap_thresh=COLLAPSE_OVERLAP,
                                            cond_thresh=KAPPA_MAX)
        widths = np.asarray(model.layer_window_widths(ell))
        merge = bool(rep["cond"] > KAPPA_MAX and rep["max_overlap"] >= TAU_MERGE)
        rows.append({
            "case": case, "seed": seed, "iter": it, "objective": objective,
            "d_objective": d_objective, "layer": ell,
            "cond": rep["cond"], "max_overlap": rep["max_overlap"],
            "pinned_count": rep["pinned_count"], "collapsed": int(rep["collapsed"]),
            "merge_trigger": int(merge),
            "max_width": float(widths.max()) if widths.size else float("nan"),
            "n_width_gt_095": int(np.sum(widths > GROW_WIDTH)) if widths.size else 0,
            "top_pair": rep["top_pairs"][0] if rep["top_pairs"] else "",
        })
    return rows


def run_case(make, seed):
    rng = np.random.default_rng(seed)
    case, X, Y, cfg = make(rng)
    model = gpc.models.DeepGP(X, Y, **cfg)
    rows = layer_rows(model, case, seed, 0, float("nan"), float("nan"))
    state = {"obj": float("nan"), "prev_check_obj": float("nan")}

    def cb(ev):
        state["obj"] = ev.objective
        if ev.iter % CHECK_EVERY == 0:
            d_obj = ev.objective - state["prev_check_obj"]
            state["prev_check_obj"] = ev.objective
            rows.extend(layer_rows(model, case, seed, ev.iter, ev.objective, d_obj))

    model.optimize(iters=ITERS, adam_lr=ADAM_LR, seed=seed, callback=cb)
    if ITERS % CHECK_EVERY != 0:  # the callback already logged iter ITERS otherwise
        d_obj = state["obj"] - state["prev_check_obj"]
        rows.extend(layer_rows(model, case, seed, ITERS, state["obj"], d_obj))
    return rows


def summarise(rows):
    print(f"{'case':<22}{'seed':>5}{'layer':>6}{'max cond':>12}{'max ov':>9}"
          f"{'max pin':>9}{'max s':>8}{'s>0.95 max':>11}{'merge checks':>14}{'final obj':>12}")
    keys = sorted({(r["case"], r["seed"], r["layer"]) for r in rows})
    for case, seed, ell in keys:
        sub = [r for r in rows if (r["case"], r["seed"], r["layer"]) == (case, seed, ell)]
        conds = [r["cond"] for r in sub]
        ovs = [r["max_overlap"] for r in sub]
        pins = [r["pinned_count"] for r in sub]
        widths = [r["max_width"] for r in sub if np.isfinite(r["max_width"])]
        wide = [r["n_width_gt_095"] for r in sub]
        merges = sum(r["merge_trigger"] for r in sub)
        fin = [r["objective"] for r in sub if np.isfinite(r["objective"])]
        print(f"{case:<22}{seed:>5}{ell:>6}{max(conds):>12.3g}{max(ovs):>9.3f}"
              f"{max(pins):>9d}{(max(widths) if widths else float('nan')):>8.3f}"
              f"{max(wide):>11d}{merges:>8d}/{len(sub):<5d}"
              f"{(fin[-1] if fin else float('nan')):>12.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("phase0_log.csv")))
    ap.add_argument("--quick", action="store_true", help="one seed, fewer iters (smoke test)")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.quick else SEEDS
    global ITERS
    if args.quick:
        ITERS = 80

    rows = []
    for make in CASES:
        for seed in seeds:
            rows.extend(run_case(make, seed))

    fields = ["case", "seed", "iter", "objective", "d_objective", "layer", "cond",
              "max_overlap", "pinned_count", "collapsed", "merge_trigger",
              "max_width", "n_width_gt_095", "top_pair"]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    summarise(rows)


if __name__ == "__main__":
    main()
