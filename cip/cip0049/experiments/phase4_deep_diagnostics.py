#!/usr/bin/env python3
"""CIP-0049 Phase 4: deep-layer merge-trigger diagnostics (no moves).

CIP-0049 Phase 4 is conditional: deep move evaluation proceeds only if the
merge trigger fires under natural training on multi-layer weight-space models.
This harness logs per-layer κ / overlap / trigger at each check.

Cases (seeds 7, 13, 29):

* ``spgp1d_2L`` — two MLP weight-space layers
* ``synth4d_2L`` — two MLP weight-space layers on the 4-d synthetic
* ``spgp1d_3L_ws_ws_pts`` — CIP-0035-style stack (ws, ws, points)
* ``spgp1d_2L_planted`` — planted near-duplicates on both ws layers (control)

Gate for pursuing deep moves: on at least one *non-planted* case, the trigger
fires in ≥2 seeds for some weight-space layer after the first check interval
(sustained / mid-training, not only an artificial plant at init).

Run from the repo root::

    PYTHONPATH=python python/.venv/bin/python \\
        cip/cip0049/experiments/phase4_deep_diagnostics.py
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
CHECK_EVERY = 40
ITERS = 400
ADAM_LR = 0.02
SEEDS = (7, 13, 29)
PLANT_NOISE = 1e-3

CASES = (
    "spgp1d_2L",
    "synth4d_2L",
    "spgp1d_3L_ws_ws_pts",
    "spgp1d_2L_planted",
)


def load_xy(case: str, seed: int):
    if case.startswith("spgp1d"):
        X, y, _, _ = _t1.load_spgp1d(seed)
        return X, y
    if case.startswith("synth4d"):
        X, y, _, _ = _t1.make_synth(4, seed)
        return X, y
    raise ValueError(case)


def build(case: str, seed: int):
    X, y = load_xy(case, seed)
    if case == "spgp1d_2L":
        m = gpc.models.DeepGP(
            X, y, layers=2, hidden=2, num_inducing=10, kernel="mlp",
            inducing="weightspace", chi=0.5, beta=5.0, learn_window_widths=True,
        )
    elif case == "synth4d_2L":
        m = gpc.models.DeepGP(
            X, y, layers=2, hidden=4, num_inducing=12, kernel="mlp",
            inducing="weightspace", chi=0.5, beta=5.0, learn_window_widths=True,
        )
    elif case == "spgp1d_3L_ws_ws_pts":
        m = gpc.models.DeepGP(
            X, y, layers=3, hidden=3, num_inducing=10, kernel="mlp",
            inducing=["weightspace", "weightspace", "points"],
            chi=0.5, beta=5.0, learn_window_widths=True,
        )
    elif case == "spgp1d_2L_planted":
        m = gpc.models.DeepGP(
            X, y, layers=2, hidden=2, num_inducing=10, kernel="mlp",
            inducing="weightspace", chi=0.5, beta=5.0, learn_window_widths=True,
        )
        for ell in range(2):
            W = np.asarray(m.layer_inducing_windows(ell))
            widths = np.asarray(m.layer_window_widths(ell))
            d1 = W.shape[1] - 1
            noise = PLANT_NOISE * np.random.default_rng(seed + 17 * ell).normal(size=d1)
            m.set_layer_window_unit(
                ell, 1, W[0, :d1] + noise, float(W[0, -1]), float(widths[0])
            )
    else:
        raise ValueError(case)
    return m


def merge_trigger(cond: float, max_overlap: float) -> bool:
    return bool(cond > KAPPA_MAX and max_overlap >= TAU_MERGE)


def run_case(case: str, seed: int, iters: int = ITERS, check_every: int = CHECK_EVERY):
    model = build(case, seed)
    rows = []
    n_layers = len(model.layer_inducing_types)
    step = 0
    while step <= iters:
        for ell in range(n_layers):
            if model.layer_inducing_types[ell] != "weightspace":
                continue
            rep = model.layer_redundancy_report(
                ell, top_n=3, overlap_thresh=COLLAPSE_OVERLAP, cond_thresh=KAPPA_MAX
            )
            widths = np.asarray(model.layer_window_widths(ell))
            pinned = int(np.sum((widths > 0.95) | (widths < 0.051 + 1e-3)))
            fire = merge_trigger(rep["cond"], rep["max_overlap"])
            rows.append(
                dict(
                    case=case,
                    seed=seed,
                    step=step,
                    layer=ell,
                    cond=rep["cond"],
                    max_overlap=rep["max_overlap"],
                    pinned=pinned,
                    trigger=int(fire),
                    elbo=float(model.elbo()),
                )
            )
        if step == iters:
            break
        model.optimize(iters=check_every, adam_lr=ADAM_LR, seed=seed, batch_size=-1)
        step += check_every
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("phase4_log.csv")))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.quick else SEEDS
    cases = CASES[:2] if args.quick else CASES

    rows = []
    for case in cases:
        for seed in seeds:
            r = run_case(case, seed)
            rows.extend(r)
            fires = sum(x["trigger"] for x in r)
            print(f"{case} seed={seed}: rows={len(r)} trigger_hits={fires}", flush=True)

    fields = [
        "case", "seed", "step", "layer", "cond", "max_overlap",
        "pinned", "trigger", "elbo",
    ]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")

    # Sustained natural trigger: non-planted, step > 0, any ws layer, ≥2 seeds.
    print("\nNatural sustained-trigger gate (non-planted, step>0, ≥2 seeds):")
    pursue = False
    for case in cases:
        if "planted" in case:
            continue
        seeds_hit = set()
        for seed in seeds:
            hit = any(
                r["trigger"] and r["step"] > 0
                for r in rows
                if r["case"] == case and r["seed"] == seed
            )
            if hit:
                seeds_hit.add(seed)
        ok = len(seeds_hit) >= 2
        pursue = pursue or ok
        print(
            f"  {case}: seeds_with_mid_trigger={sorted(seeds_hit)}  "
            f"{'PASS' if ok else 'no'}"
        )

    planted_init = any(
        r["trigger"] and r["step"] == 0 and "planted" in r["case"] for r in rows
    )
    print(f"\nPlanted init trigger (control): {'yes' if planted_init else 'no'}")
    print(
        f"\nPursue deep move comparison: {'YES' if pursue else 'NO — moves stay off by default'}"
    )
    # Exit 0 always: a negative gate is a valid Phase 4 outcome, not a harness failure.
    sys.exit(0)


if __name__ == "__main__":
    main()
