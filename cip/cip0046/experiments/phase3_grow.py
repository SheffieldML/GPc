#!/usr/bin/env python3
"""CIP-0046 Phase 3: grow move and matched M+1 control.

Setting: the Phase 2 setup on the synthetic 4-d cases (collapsed DTCVAR, odd windows,
trained widths, L-BFGS), with the paired replicate design of Phase 2 (jittered starts,
the same jitter for every arm).

Grow trigger (CIP-0046): a check every ``CHECK_EVERY`` steps, from step 40 to
``MAX_PRE``. It fires when at least one unit is pinned at the width bound (s > 0.95) and
the NLL improved by less than ``PLATEAU_TOL`` nats over the last ``CHECK_EVERY`` steps.
Every arm shares the same pre-phase, so the grow point is the same for all arms.

Arms (all continue for ``POST_ITERS`` steps in chunks of ``CHUNK`` after the grow point):

* ``no_move``: M units, no growth. Reference.
* ``grow_struct``: split the widest unit into two at width s/sqrt(2) and offsets a ± 0.59 s,
  giving M+1 units. This is the CIP-0046 grow move.
* ``grow_random``: M+1 units, the same M units as no_move, plus one extra unit placed at
  random. This is the matched M+1 control of CIP-0046 Phase 3: it has the same capacity,
  so any gain of grow_struct over it is not capacity.

The extra unit in grow_random takes a random direction (unit normal scaled to the mean
direction norm), the offset of a randomly chosen existing unit, and the median width of the
existing units.

Gate (CIP-0046 Phase 3): on synth_4d_clean and synth_4d_planted_dups, grow_struct beats
grow_random by more than 1 nat on at least two of three seeds. Seeds are read through the
per-seed median of the paired difference over the replicates.

Run from the repo root::

    PYTHONPATH=python python/.venv/bin/python cip/cip0046/experiments/phase3_grow.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase2_merge as p  # noqa: E402  (build, width, shared settings)
import table1_baseline as t1  # noqa: E402

gpc = t1.gpc
SEEDS = p.SEEDS
REPS = p.REPS
EPS = p.EPS
CHUNK = p.CHUNK
CHECK_EVERY = p.CHECK_EVERY
POST_ITERS = p.POST_ITERS
A_MIN = p.A_MIN
S_MIN, S_MAX = p.S_MIN, p.S_MAX
SPLIT_OFFSET = p.SPLIT_OFFSET
PIN = 0.95
PLATEAU_TOL = 1.0
MAX_PRE = 200

CASES = ("synth_4d_clean", "synth_4d_planted_dups")
ARMS = ("no_move", "grow_struct", "grow_random")


def construct(case: str, seed: int, M: int):
    """Fresh model with M windows on the case's training data (weight-space init is
    data-independent, so Z only sets M)."""
    _, (X_tr, y_tr, _, _) = t1.make_case(p.base_case(case), seed)
    model = gpc.SparseGPRegression(
        X_tr, y_tr, X_tr[:M].copy(),
        kernel="mlp", approx="dtcvar", inducing="weightspace",
        learn_window_widths=True, odd_parity=True,
    )
    model.set_optimiser("lbfgs")
    return model


def widths(model, M: int) -> np.ndarray:
    return np.array([p.width(model, j) for j in range(M)])


def pre_phase(case: str, seed: int, rep: int):
    """Deterministic pre-phase shared by all arms: build, jitter, then chunks with checks.

    Returns (model, grow_step) with grow_step None if the trigger never fires by MAX_PRE.
    """
    M, model, _ = p.build(case, seed)
    if rep is not None:
        v = model.opt_params()
        model.set_opt_params(v + EPS * np.random.default_rng(10_000 + rep).normal(size=v.shape))
    history = {0: float(model.objective())}
    it = 0
    while it < MAX_PRE:
        model.optimize(iters=CHUNK)
        it += CHUNK
        history[it] = float(model.objective())
        if it % CHECK_EVERY == 0:
            pinned = int(np.sum(widths(model, M) > PIN))
            improvement = history[it - CHECK_EVERY] - history[it]
            if pinned >= 1 and improvement < PLATEAU_TOL:
                return model, it, dict(pinned=pinned, improvement=improvement,
                                       max_s=float(widths(model, M).max()))
    return model, None, dict(pinned=int(np.sum(widths(model, M) > PIN)), improvement=np.nan,
                             max_s=float(widths(model, M).max()))


def grow_model(old, case: str, seed: int, arm: str, rng: np.random.Generator):
    """Return an M+1 model that carries over every old unit and the kernel/beta exactly."""
    W = old.inducing_windows()
    M, dd = W.shape
    d1 = dd - 1
    s = widths(old, M)
    v_old = old.opt_params()
    n_ind_old = M * dd + M
    tail_old = v_old[n_ind_old:]
    new = construct(case, seed, M + 1)
    w = max(range(M), key=lambda k: (s[k], -k))  # widest unit
    dir_w = W[w, :d1].copy()
    a_w = float(W[w, -1])
    if arm == "grow_struct":
        half = float(np.clip(s[w] / np.sqrt(2.0), S_MIN, S_MAX))
        delta = SPLIT_OFFSET * s[w]
        new_dir, new_a, new_s = dir_w, max(a_w + delta, A_MIN + 1e-6), half
    elif arm == "grow_random":
        norms = np.linalg.norm(W[:, :d1], axis=1)
        u = rng.normal(size=d1)
        new_dir = u / np.linalg.norm(u) * float(np.mean(norms))
        new_a = float(W[rng.integers(M), -1])
        new_a = max(new_a, A_MIN + 1e-6)
        new_s = float(np.clip(np.median(s), S_MIN, S_MAX))
    else:
        raise ValueError(arm)
    new.set_window_unit(M, new_dir, new_a, new_s)
    v_new = new.opt_params()
    # Carry over the old optimiser entries exactly: W is column-major with dd columns of
    # length M in the old layout and M+1 in the new one; widths follow; kernel/beta tail last.
    for c in range(dd):
        v_new[c * (M + 1): c * (M + 1) + M] = v_old[c * M: c * M + M]
    v_new[dd * (M + 1): dd * (M + 1) + M] = v_old[dd * M: dd * M + M]
    assert len(v_new) - dd * (M + 1) - (M + 1) == len(tail_old)
    v_new[dd * (M + 1) + (M + 1):] = tail_old
    new.set_opt_params(v_new)
    if arm == "grow_struct":
        new.set_window_unit(w, dir_w, max(a_w - delta, A_MIN + 1e-6), half)
    # Exact carry-over check on units that are not modified (raw readback).
    Wn = new.inducing_windows()
    keep = [k for k in range(M) if not (arm == "grow_struct" and k == w)]
    assert np.allclose(Wn[keep], W[keep], atol=1e-12, rtol=0.0)
    return new


def run(case: str, seed: int, rep: int, arm: str):
    model, t_grow, info = pre_phase(case, seed, rep)
    M = model.inducing_windows().shape[0]
    rng = np.random.default_rng(100_000 * seed + rep + 7)
    row = dict(case=case, seed=seed, rep=rep, arm=arm, M=M, grew=0,
               t_grow=-1 if t_grow is None else t_grow,
               pinned_at_check=info["pinned"], improvement_at_check=info["improvement"],
               max_s_at_check=info["max_s"], nll_at_grow=np.nan, nll_after_grow=np.nan)
    if arm != "no_move" and t_grow is not None:
        model = grow_model(model, case, seed, arm, rng)
        row["grew"] = 1
        row["M"] = M + 1
        row["nll_after_grow"] = float(model.objective())
    for _ in range(POST_ITERS // CHUNK):
        model.optimize(iters=CHUNK)
    row["final_nll"] = float(model.objective())
    return row


def run_isolated(case: str, seed: int, rep: int, arm: str):
    """Run one arm in a fresh interpreter.

    The L-BFGS driver (ndlfortran.f, LBFGS) keeps SAVE state between calls, and that
    state carries over when the next model has a different parameter count (M versus
    M+1). Each arm therefore starts in a new process so that all arms begin identically.
    """
    import json
    import os
    import subprocess

    env = dict(os.environ)
    out = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--one", case, str(seed), str(rep), arm],
        capture_output=True, text=True, env=env, check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "phase3_grow.csv"))
    ap.add_argument("--one", nargs=4, metavar=("CASE", "SEED", "REP", "ARM"),
                    help="internal: run a single arm and print its row as JSON")
    args = ap.parse_args()
    if args.one:
        import json
        case, seed, rep, arm = args.one
        row = run(case, int(seed), int(rep), arm)
        print(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v)
                          for k, v in row.items()}))
        return

    rows = []
    for case in CASES:
        for seed in SEEDS:
            for rep in range(REPS):
                for arm in ARMS:
                    rows.append(run_isolated(case, seed, rep, arm))
    fields = ["case", "seed", "rep", "arm", "M", "grew", "t_grow", "pinned_at_check",
              "improvement_at_check", "max_s_at_check", "nll_after_grow", "final_nll"]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")

    fin = {(r["case"], r["arm"], r["seed"], r["rep"]): r for r in rows}
    gate_ok = True
    print(f"{'case':<22}{'seed':>5}{'grew/trig':>11}{'struct-random median':>22}"
          f"{'better':>8}{'struct-no_move':>17}")
    for case in CASES:
        seeds_pass = 0
        for seed in SEEDS:
            reps = range(REPS)
            trig = sum(fin[(case, "grow_struct", seed, k)]["grew"] for k in reps)
            d = np.array([fin[(case, "grow_struct", seed, k)]["final_nll"]
                          - fin[(case, "grow_random", seed, k)]["final_nll"] for k in reps])
            dn = np.array([fin[(case, "grow_struct", seed, k)]["final_nll"]
                           - fin[(case, "no_move", seed, k)]["final_nll"] for k in reps])
            med = float(np.median(d))
            if med < -1.0:
                seeds_pass += 1
            print(f"{case:<22}{seed:>5}{f'{trig}/{REPS}':>11}{med:>+22.2f}"
                  f"{int(np.sum(d < 0)):>5}/{REPS}{float(np.median(dn)):>+17.2f}")
        ok = seeds_pass >= 2
        gate_ok = gate_ok and ok
        print(f"  {case}: seeds with grow_struct beating grow_random by > 1 nat: "
              f"{seeds_pass}/3 -> {'pass' if ok else 'fail'}")
    print(f"Phase 3 gate (both cases): {'pass' if gate_ok else 'fail'}")


if __name__ == "__main__":
    main()
