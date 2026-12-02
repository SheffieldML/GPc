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
import re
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
ANGLE_ARMS = ("grow_angle30", "grow_angle60", "grow_angle90")
COLLAPSE_OVERLAP = p.COLLAPSE_OVERLAP
KAPPA_MAX = p.KAPPA_MAX

# Dimension and starting-size sweep (dimensionality check). Names "synth_d{D}_M{M}_clean"
# use make_synth(D, seed) with M starting windows. Patched onto table1_baseline.make_case
# so the phase2 and phase3 plumbing is unchanged (and it also applies in --one subprocesses).
_SYNTH_RE = re.compile(r"synth_d(\d+)_M(\d+)_clean$")
_orig_make_case = t1.make_case


def _make_case_any(name: str, seed: int):
    m = _SYNTH_RE.match(name)
    if m is None:
        return _orig_make_case(name, seed)
    D, M = int(m.group(1)), int(m.group(2))
    return M, t1._t1.make_synth(D, seed)


t1.make_case = _make_case_any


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
    v_old = old.raw_opt_params()
    n_ind_old = M * dd + M
    tail_old = v_old[n_ind_old:]
    new = construct(case, seed, M + 1)
    w = max(range(M), key=lambda k: (s[k], -k))  # widest unit
    dir_w = W[w, :d1].copy()
    a_w = float(W[w, -1])
    split_w = arm == "grow_struct" or arm.startswith("grow_angle")
    if split_w:
        half = float(np.clip(s[w] / np.sqrt(2.0), S_MIN, S_MAX))
        delta = SPLIT_OFFSET * s[w]
        if arm == "grow_struct":
            # Same direction for both halves (the original split).
            w_dir = dir_w
            new_dir = dir_w
        else:
            # Symmetry-broken split: rotate the parent direction by +theta and -theta within
            # the plane spanned by the parent ridge direction v and a random unit u ⊥ v.
            theta = np.deg2rad(float(arm[len("grow_angle"):]))
            norms = np.linalg.norm(W[:, :d1], axis=1)
            v = dir_w / np.linalg.norm(dir_w)
            u = rng.normal(size=d1)
            u -= (u @ v) * v
            u /= np.linalg.norm(u)
            scale = float(np.mean(norms))
            w_dir = (np.cos(theta) * v + np.sin(theta) * u) * scale
            new_dir = (np.cos(theta) * v - np.sin(theta) * u) * scale
        new_a = max(a_w + delta, A_MIN + 1e-6)
        new_s = half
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
    v_new = new.raw_opt_params()
    # Carry over the old optimiser entries exactly: W is column-major with dd columns of
    # length M in the old layout and M+1 in the new one; widths follow; kernel/beta tail last.
    for c in range(dd):
        v_new[c * (M + 1): c * (M + 1) + M] = v_old[c * M: c * M + M]
    v_new[dd * (M + 1): dd * (M + 1) + M] = v_old[dd * M: dd * M + M]
    assert len(v_new) - dd * (M + 1) - (M + 1) == len(tail_old)
    v_new[dd * (M + 1) + (M + 1):] = tail_old
    new.set_raw_opt_params(v_new)
    if split_w:
        new.set_window_unit(w, w_dir, max(a_w - delta, A_MIN + 1e-6), half)
    # Exact carry-over check on units that are not modified (raw readback).
    Wn = new.inducing_windows()
    keep = [k for k in range(M) if not (split_w and k == w)]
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
        rep_g = model.redundancy_report(top_n=3, overlap_thresh=COLLAPSE_OVERLAP,
                                        cond_thresh=KAPPA_MAX)
        row["cond_after_grow"] = rep_g["cond"]
        row["max_overlap_after_grow"] = rep_g["max_overlap"]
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
    ap.add_argument("--out", default=str(HERE / "phase3_angle.csv"))
    ap.add_argument("--arms", default=",".join(ARMS + ANGLE_ARMS),
                    help="comma-separated arms (default: all)")
    ap.add_argument("--cases", default=",".join(CASES), help="comma-separated cases")
    ap.add_argument("--workers", type=int, default=4)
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

    from concurrent.futures import ThreadPoolExecutor

    arms = args.arms.split(",")
    cases = args.cases.split(",")
    jobs = [(case, seed, rep, arm) for case in cases for seed in SEEDS
            for rep in range(REPS) for arm in arms]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(lambda j: run_isolated(*j), jobs))
    fields = ["case", "seed", "rep", "arm", "M", "grew", "t_grow", "pinned_at_check",
              "improvement_at_check", "max_s_at_check", "nll_after_grow", "final_nll",
              "cond_after_grow", "max_overlap_after_grow"]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")

    fin = {(r["case"], r["arm"], r["seed"], int(r["rep"])): r for r in rows}
    split_arms = [a for a in arms if a.startswith("grow_struct") or a.startswith("grow_angle")]
    for case in cases:
        trig = {s: sum(fin[(case, split_arms[0] if split_arms else "no_move", s, k)]["grew"]
                       for k in range(REPS)) for s in SEEDS}
        print(f"{case}: trigger fired in {trig} of {REPS} replicates per seed")
    print("gate per split arm: median paired (arm minus grow_random) per seed, and")
    print("replicates where the arm is better; pass needs median < -1 on >= 2 of 3 seeds.")
    print(f"{'case':<22}{'arm':<14}{'seed':>5}{'median vs random':>18}{'better':>9}"
          f"{'median vs no_move':>19}{'cond after':>12}{'maxov after':>13}")
    for arm in split_arms:
        gate_ok = True
        for case in cases:
            seeds_pass = 0
            for seed in SEEDS:
                reps = range(REPS)
                d = np.array([fin[(case, arm, seed, k)]["final_nll"]
                              - fin[(case, "grow_random", seed, k)]["final_nll"] for k in reps])
                dn = np.array([fin[(case, arm, seed, k)]["final_nll"]
                               - fin[(case, "no_move", seed, k)]["final_nll"] for k in reps])
                cond = np.median([float(fin[(case, arm, seed, k)]["cond_after_grow"]) for k in reps])
                mov = np.median([float(fin[(case, arm, seed, k)]["max_overlap_after_grow"]) for k in reps])
                med = float(np.median(d))
                if med < -1.0:
                    seeds_pass += 1
                print(f"{case:<22}{arm:<14}{seed:>5}{med:>+18.2f}"
                      f"{int(np.sum(d < 0)):>6}/{REPS}{float(np.median(dn)):>+19.2f}"
                      f"{cond:>12.3g}{mov:>13.3f}")
            ok = seeds_pass >= 2
            gate_ok = gate_ok and ok
            print(f"  {arm} on {case}: {seeds_pass}/3 seeds beat grow_random by > 1 nat "
                  f"-> {'pass' if ok else 'fail'}")
        print(f"Phase 3 gate for {arm} (both cases): {'pass' if gate_ok else 'fail'}\n")


if __name__ == "__main__":
    main()
