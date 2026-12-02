#!/usr/bin/env python3
"""CIP-0049 Phase 0: K_uu redundancy diagnostics on single-layer weight-space CSvgp.

No moves are made. Every ``CHECK_EVERY`` Adam steps we read the layer-0
redundancy report and per-unit window widths, and record the merge trigger
used by CIP-0046 / CIP-0049:

  merge trigger: cond > KAPPA_MAX and max_overlap >= TAU_MERGE

Cases: ``spgp1d_clean``, ``spgp1d_planted_dups``, ``synth_4d_clean``,
``synth_4d_planted_dups``. Seeds 7, 13, 29. Gate: the trigger fires in at
least two seeds for at least one case.

Run from the repo root after ``make -C python``::

    PYTHONPATH=python python/.venv/bin/python \\
        cip/cip0049/experiments/phase0_svgp_diagnostics.py

Writes ``phase0_log.csv`` beside this file and prints a per-case summary.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

import gpc  # noqa: E402

_t1_spec = importlib.util.spec_from_file_location(
    "cip0045_table1", _ROOT / "cip" / "cip0045" / "experiments" / "reproduce_table1.py"
)
_t1 = importlib.util.module_from_spec(_t1_spec)
_t1_spec.loader.exec_module(_t1)

KAPPA_MAX = 1e5
TAU_MERGE = 0.95
COLLAPSE_OVERLAP = 0.98
GROW_WIDTH = 0.95
CHECK_EVERY = 40
ITERS = 400
ADAM_LR = 0.02
SEEDS = (7, 13, 29)
PLANT_NOISE = 1e-3

CASE_M = {
    "spgp1d_clean": 12,
    "spgp1d_planted_dups": 12,
    "synth_4d_clean": 16,
    "synth_4d_planted_dups": 16,
}
CASES = tuple(CASE_M.keys())


def load_case(name: str, seed: int):
    base = name.replace("_planted_dups", "_clean")
    if base == "spgp1d_clean":
        return _t1.load_spgp1d(seed)
    if base == "synth_4d_clean":
        return _t1.make_synth(4, seed)
    raise ValueError(name)


def build(case: str, seed: int):
    X_tr, y_tr, X_te, y_te = load_case(case, seed)
    M = CASE_M[case]
    model = gpc.models.DeepGP(
        X_tr,
        y_tr,
        layers=1,
        hidden=X_tr.shape[1],
        num_inducing=M,
        kernel="mlp",
        inducing="weightspace",
        chi=0.5,
        beta=5.0,
        learn_window_widths=True,
    )
    if case.endswith("_planted_dups"):
        W = np.asarray(model.layer_inducing_windows(0))
        widths = np.asarray(model.layer_window_widths(0))
        d1 = W.shape[1] - 1
        noise = PLANT_NOISE * np.random.default_rng(seed).normal(size=d1)
        model.set_layer_window_unit(0, 1, W[0, :d1] + noise, float(W[0, -1]), float(widths[0]))
    return model, (X_tr, y_tr, X_te, y_te)


def merge_trigger(cond: float, max_overlap: float) -> bool:
    return bool(cond > KAPPA_MAX and max_overlap >= TAU_MERGE)


def layer_row(model, case, seed, it, objective, d_objective):
    rep = model.layer_redundancy_report(
        0, top_n=3, overlap_thresh=COLLAPSE_OVERLAP, cond_thresh=KAPPA_MAX
    )
    widths = np.asarray(model.layer_window_widths(0))
    return {
        "case": case,
        "seed": seed,
        "iter": it,
        "objective": objective,
        "d_objective": d_objective,
        "layer": 0,
        "cond": rep["cond"],
        "max_overlap": rep["max_overlap"],
        "pinned_count": rep["pinned_count"],
        "collapsed": int(rep["collapsed"]),
        "merge_trigger": int(merge_trigger(rep["cond"], rep["max_overlap"])),
        "max_width": float(widths.max()) if widths.size else float("nan"),
        "n_width_gt_095": int(np.sum(widths > GROW_WIDTH)) if widths.size else 0,
        "top_pair": rep["top_pairs"][0] if rep["top_pairs"] else "",
    }


def run_case(case: str, seed: int):
    model, _ = build(case, seed)
    rows = [layer_row(model, case, seed, 0, float("nan"), float("nan"))]
    state = {"obj": float("nan"), "prev_check_obj": float("nan")}

    def cb(ev):
        state["obj"] = ev.objective
        if ev.iter % CHECK_EVERY == 0:
            d_obj = ev.objective - state["prev_check_obj"]
            state["prev_check_obj"] = ev.objective
            rows.append(layer_row(model, case, seed, ev.iter, ev.objective, d_obj))

    model.optimize(iters=ITERS, adam_lr=ADAM_LR, seed=seed, callback=cb)
    if ITERS % CHECK_EVERY != 0:
        d_obj = state["obj"] - state["prev_check_obj"]
        rows.append(layer_row(model, case, seed, ITERS, state["obj"], d_obj))
    return rows


def summarise(rows):
    print(
        f"{'case':<24}{'seed':>5}{'max cond':>12}{'max ov':>9}"
        f"{'max pin':>9}{'max s':>8}{'s>0.95':>8}{'merge checks':>14}{'final obj':>12}"
    )
    keys = sorted({(r["case"], r["seed"]) for r in rows})
    for case, seed in keys:
        sub = [r for r in rows if (r["case"], r["seed"]) == (case, seed)]
        conds = [r["cond"] for r in sub]
        ovs = [r["max_overlap"] for r in sub]
        pins = [r["pinned_count"] for r in sub]
        widths = [r["max_width"] for r in sub if np.isfinite(r["max_width"])]
        wide = [r["n_width_gt_095"] for r in sub]
        merges = sum(r["merge_trigger"] for r in sub)
        fin = [r["objective"] for r in sub if np.isfinite(r["objective"])]
        print(
            f"{case:<24}{seed:>5}{max(conds):>12.3g}{max(ovs):>9.3f}"
            f"{max(pins):>9d}{(max(widths) if widths else float('nan')):>8.3f}"
            f"{max(wide):>8d}{merges:>8d}/{len(sub):<5d}"
            f"{(fin[-1] if fin else float('nan')):>12.3f}"
        )

    # Phase 0 gate: trigger fires in ≥2 seeds for ≥1 case.
    print("\nGate (merge trigger in ≥2 seeds for ≥1 case):")
    passed = False
    for case in CASES:
        seeds_hit = {
            r["seed"]
            for r in rows
            if r["case"] == case and r["merge_trigger"]
        }
        ok = len(seeds_hit) >= 2
        passed = passed or ok
        print(f"  {case}: seeds with trigger={sorted(seeds_hit)}  {'PASS' if ok else 'fail'}")
    print(f"Overall: {'PASS' if passed else 'FAIL'}")
    return passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("phase0_log.csv")))
    ap.add_argument("--quick", action="store_true", help="one seed, fewer iters (smoke)")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.quick else SEEDS
    global ITERS
    if args.quick:
        ITERS = 80

    rows = []
    for case in CASES:
        for seed in seeds:
            rows.extend(run_case(case, seed))

    fields = [
        "case",
        "seed",
        "iter",
        "objective",
        "d_objective",
        "layer",
        "cond",
        "max_overlap",
        "pinned_count",
        "collapsed",
        "merge_trigger",
        "max_width",
        "n_width_gt_095",
        "top_pair",
    ]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")
    ok = summarise(rows)
    sys.exit(0 if ok or args.quick else 1)


if __name__ == "__main__":
    main()
