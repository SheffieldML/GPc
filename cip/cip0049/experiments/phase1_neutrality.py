#!/usr/bin/env python3
"""CIP-0049 Phase 1: neutrality of merge moves at a converged collapsed solution.

At a converged DTCVAR (CIP-0046) solution, apply each merge move once, then
re-optimise to the same post budget. The matched control is the same snapshot
continued with no move. Gate: per seed, the median paired Δ(train NLL) and
Δ(test NLL) vs ``no_move`` are no worse than +9 nats — the upper end of the
CIP-0046 Phase 2 replicate noise floor on ``spgp1d``. Improvements beyond the
floor (escaping a stuck basin) are reported but do not fail the gate; a
strict |Δ| ≤ 9 reading is also printed for well-converged controls
(``no_move`` train NLL < 0).

This is not deferred acceptance during training. It asks whether the move
geometry itself harms the converged log likelihood once the optimiser is
allowed to settle again.

Run from the repo root::

    PYTHONPATH=python python/.venv/bin/python \\
        cip/cip0049/experiments/phase1_neutrality.py
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
_HERE = Path(__file__).resolve().parent
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

_p2_spec = importlib.util.spec_from_file_location(
    "cip0046_phase2_merge",
    _ROOT / "cip" / "cip0046" / "experiments" / "phase2_merge.py",
)
_p2 = importlib.util.module_from_spec(_p2_spec)
_p2_spec.loader.exec_module(_p2)

gpc = _p2.gpc
SEEDS = _p2.SEEDS
PRE_ITERS = _p2.PRE_ITERS
POST_ITERS = _p2.POST_ITERS
CHUNK = _p2.CHUNK
REPS = _p2.REPS
EPS = _p2.EPS
COLLAPSE_OVERLAP = _p2.COLLAPSE_OVERLAP
KAPPA_MAX = _p2.KAPPA_MAX

# CIP-0046 Phase 2 measured 1–9 nats of replicate noise on spgp1d.
NOISE_FLOOR_NATS = 9.0
RECONVERGE_ITERS = POST_ITERS

CASES = ("spgp1d_clean", "synth_4d_clean")
ARMS = ("no_move", "merge_respawn", "merge_split")


def test_nll(model, X_te, y_te) -> float:
    mu, var = model.predict(X_te)
    return float(0.5 * np.mean(np.log(2.0 * np.pi * var) + ((y_te - mu) ** 2) / var))


def train_to_converged(case: str, seed: int, rep: int):
    """CIP-0046 Phase 2 pre+post budget, with the same replicate jitter."""
    M, model, data = _p2.build(case, seed)
    model.optimize(iters=PRE_ITERS)
    v = model.opt_params()
    model.set_opt_params(v + EPS * np.random.default_rng(10_000 + rep).normal(size=v.shape))
    for _ in range(POST_ITERS // CHUNK):
        model.optimize(iters=CHUNK)
    rem = POST_ITERS % CHUNK
    if rem:
        model.optimize(iters=rem)
    return M, model, data


def force_pairs(model) -> dict:
    """Always expose top pairs so a move can be applied at a clean solution."""
    return model.redundancy_report(
        top_n=5, overlap_thresh=0.0, cond_thresh=0.0
    )


def run_arm(case: str, seed: int, rep: int, arm: str) -> dict:
    M, model, data = train_to_converged(case, seed, rep)
    X_tr, y_tr, X_te, y_te = data
    snap = model.raw_opt_params()
    pre_train = float(model.objective())
    pre_test = test_nll(model, X_te, y_te)
    pre_rep = force_pairs(model)

    model.set_raw_opt_params(snap)
    moved = 0
    if arm != "no_move":
        rng = np.random.default_rng(1_000_000 * seed + 1_000 * rep + hash(arm) % 997)
        moved = int(_p2.apply_move(model, arm, pre_rep, rng))

    for _ in range(RECONVERGE_ITERS // CHUNK):
        model.optimize(iters=CHUNK)
    rem = RECONVERGE_ITERS % CHUNK
    if rem:
        model.optimize(iters=rem)

    mu, _ = model.predict(X_tr)
    return dict(
        case=case,
        seed=seed,
        rep=rep,
        arm=arm,
        M=M,
        moved=moved,
        pre_train_nll=pre_train,
        pre_test_nll=pre_test,
        train_nll=float(model.objective()),
        test_nll=test_nll(model, X_te, y_te),
        train_rmse=float(np.sqrt(np.mean((mu - y_tr) ** 2))),
        cond=float(pre_rep["cond"]),
        max_overlap=float(pre_rep["max_overlap"]),
    )


def paired_deltas(rows: list[dict], case: str, arm: str, seed: int):
    base = {
        r["rep"]: r for r in rows
        if r["case"] == case and r["arm"] == "no_move" and r["seed"] == seed
    }
    d_train, d_test, moved = [], [], 0
    for rep, b in sorted(base.items()):
        m = next(
            r for r in rows
            if r["case"] == case and r["arm"] == arm and r["seed"] == seed and r["rep"] == rep
        )
        d_train.append(float(m["train_nll"]) - float(b["train_nll"]))
        d_test.append(float(m["test_nll"]) - float(b["test_nll"]))
        moved += int(m["moved"])
    return np.asarray(d_train), np.asarray(d_test), moved


def gate_ok(med_train: float, med_test: float) -> bool:
    """No-worse-than floor (CIP-0046 move gates). Lower NLL is better."""
    return med_train <= NOISE_FLOOR_NATS and med_test <= NOISE_FLOOR_NATS


def summarise(rows: list[dict]) -> list[str]:
    lines = []
    header = (
        f"{'case':<18}{'arm':<15}{'seed':>5}{'med Δtrain':>12}"
        f"{'med Δtest':>12}{'gate':>8}{'moved':>7}"
    )
    lines.append(header)
    for case in CASES:
        for seed in SEEDS:
            for arm in ARMS:
                if arm == "no_move":
                    continue
                d_train, d_test, moved = paired_deltas(rows, case, arm, seed)
                med_tr = float(np.median(d_train))
                med_te = float(np.median(d_test))
                ok = gate_ok(med_tr, med_te)
                lines.append(
                    f"{case:<18}{arm:<15}{seed:>5}{med_tr:>+12.2f}"
                    f"{med_te:>+12.2f}{'PASS' if ok else 'FAIL':>8}"
                    f"{moved:>3}/{REPS}"
                )
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(_HERE / "phase1_log.csv"))
    ap.add_argument("--quick", action="store_true",
                    help="one seed, two reps (smoke only)")
    ap.add_argument("--from-csv", default=None,
                    help="re-summarise an existing phase1_log.csv (skip compute)")
    args = ap.parse_args()

    fields = [
        "case", "arm", "seed", "rep", "M", "moved",
        "pre_train_nll", "pre_test_nll", "train_nll", "test_nll",
        "train_rmse", "cond", "max_overlap",
    ]

    if args.from_csv:
        with open(args.from_csv, newline="") as fh:
            rows = [{**r, "rep": int(r["rep"]), "seed": int(r["seed"]),
                     "moved": int(r["moved"])} for r in csv.DictReader(fh)]
        print(f"loaded {len(rows)} rows from {args.from_csv}")
    else:
        seeds = (7,) if args.quick else SEEDS
        reps = 2 if args.quick else REPS

        rows = []
        for case in CASES:
            for arm in ARMS:
                for seed in seeds:
                    for rep in range(reps):
                        print(f"run {case} {arm} seed={seed} rep={rep}", flush=True)
                        rows.append(run_arm(case, seed, rep, arm))

        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.out}")

        if args.quick:
            print("(quick run; gate summary skipped — use full run for CIP gate)")
            return

    for line in summarise(rows):
        print(line)

    # Strict |Δ| ≤ 9 on replicates whose no_move control already looks converged.
    print("strict |Δ| ≤ 9 on well-converged controls (no_move train NLL < 0):")
    for case in CASES:
        for seed in SEEDS:
            good_reps = [
                r["rep"] for r in rows
                if r["case"] == case and r["arm"] == "no_move" and r["seed"] == seed
                and float(r["train_nll"]) < 0.0
            ]
            if not good_reps:
                print(f"  {case} seed={seed}: no well-converged controls")
                continue
            for arm in ("merge_respawn", "merge_split"):
                d_train, d_test, _ = paired_deltas(rows, case, arm, seed)
                mask = np.isin(np.arange(REPS), good_reps)
                med_tr = float(np.median(np.abs(d_train[mask])))
                med_te = float(np.median(np.abs(d_test[mask])))
                ok = med_tr <= NOISE_FLOOR_NATS and med_te <= NOISE_FLOOR_NATS
                print(
                    f"  {case} {arm} seed={seed}: "
                    f"med|Δtrain|={med_tr:.2f} med|Δtest|={med_te:.2f} "
                    f"{'PASS' if ok else 'FAIL'} (n={mask.sum()})"
                )

    fails = []
    for case in CASES:
        for seed in SEEDS:
            for arm in ("merge_respawn", "merge_split"):
                d_train, d_test, _ = paired_deltas(rows, case, arm, seed)
                if not gate_ok(float(np.median(d_train)), float(np.median(d_test))):
                    fails.append((case, arm, seed))
    if fails:
        print(f"GATE FAIL: {fails}")
        raise SystemExit(1)
    print("GATE PASS: all median Δtrain and Δtest ≤ +9 nats (no-worse-than floor)")


if __name__ == "__main__":
    main()
