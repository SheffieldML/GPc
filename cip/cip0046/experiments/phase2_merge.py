#!/usr/bin/env python3
"""CIP-0046 Phase 2: merge moves under deferred acceptance.

Each run is the Phase 1 setup (one-layer MLP, collapsed DTCVAR, odd windows, trained
widths, L-BFGS) with ``PRE_ITERS`` pre-iterations and ``POST_ITERS`` post-iterations.
Post-iterations are driven in chunks of ``CHUNK`` steps for every arm, so the no-move
arm is the reference trajectory for every comparison.

Arms:

* ``no_move``: chunks only. Reference trajectory.
* ``merge_respawn``: at each check (every ``CHECK_EVERY`` steps), if the merge trigger
  fires, remove the colliding unit and respawn it along a least-covered direction.
* ``merge_split``: same trigger; remove the colliding unit and split the widest unit.
* ``forced_reject``: attempts merge_respawn at every check, always rolls back. It must
  reproduce ``no_move`` bitwise; this is the restoration gate.

Deferred acceptance at a check (CIP-0046 Detailed Description):

1. Snapshot the full optimiser vector.
2. Control: run one chunk with no move. Record its objective and vector.
3. Restore the snapshot, apply the move, run one chunk.
4. Commit the moved state if its objective is lower than the control. Otherwise restore
   the control vector exactly (the no-move trajectory continues).

Run from the repo root::

    PYTHONPATH=python python/.venv/bin/python cip/cip0046/experiments/phase2_merge.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import table1_baseline as t1  # noqa: E402  (shared case loaders and Phase 1 settings)

gpc = t1.gpc
SEEDS = t1.SEEDS
PRE_ITERS = t1.PRE_ITERS
POST_ITERS = t1.POST_ITERS
KAPPA_MAX = t1.KAPPA_MAX
TAU_MERGE = t1.TAU_MERGE
COLLAPSE_OVERLAP = t1.COLLAPSE_OVERLAP
EPS = 1e-9          # replicate jitter on the pre-move vector (noise floor study)
REPS = 8
CHUNK = 20          # k: evaluation steps per deferred-acceptance decision
CHECK_EVERY = 40    # T: trigger check interval
SPLIT_OFFSET = 0.59 # a ± 0.59 s for merge with split
A_MIN = 0.05        # odd-offset guard (CInducingWeightSpace::oddOffsetMin)
S_MIN, S_MAX = 0.051, 0.99
PLANT_NOISE = 1e-3
N_CAND = 512

CASES = ("spgp1d_clean", "spgp1d_planted_dups", "synth_4d_clean", "synth_4d_planted_dups")
ARMS = ("no_move", "merge_respawn", "merge_split", "forced_reject")
MOVE_ARMS = ("merge_respawn", "merge_split")


def merge_trigger(cond: float, max_overlap: float) -> bool:
    """CIP-0046 merge trigger: kappa(K_uu) > kappa_max and max overlap >= tau_merge."""
    return bool(cond > KAPPA_MAX and max_overlap >= TAU_MERGE)


def base_case(case: str) -> str:
    return case.replace("_planted_dups", "_clean")


def build(case: str, seed: int):
    """Phase 1 model; for planted cases, unit 1 is set to a near-copy of unit 0 at init."""
    M, (X_tr, y_tr, X_te, y_te) = t1.make_case(base_case(case), seed)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_tr), size=M, replace=False)
    model = gpc.SparseGPRegression(
        X_tr, y_tr, X_tr[idx].copy(),
        kernel="mlp", approx="dtcvar", inducing="weightspace",
        learn_window_widths=True, odd_parity=True,
    )
    model.set_optimiser("lbfgs")
    if case.endswith("_planted_dups"):
        W = model.inducing_windows()
        d1 = W.shape[1] - 1
        noise = PLANT_NOISE * rng.normal(size=d1)
        model.set_window_unit(1, W[0, :d1] + noise, float(W[0, -1]), width(model, 0))
    return M, model, (X_tr, y_tr, X_te, y_te)


def width(model, j: int) -> float:
    return float(model.get_by_path(f"inducing.window_width.{j}"))


def state_row(model, data, case, seed, arm, phase, it, extra=None):
    X_tr, y_tr, X_te, y_te = data
    rep = model.redundancy_report(top_n=3, overlap_thresh=COLLAPSE_OVERLAP,
                                  cond_thresh=KAPPA_MAX)
    mu, _ = model.predict(X_tr)
    row = dict(case=case, seed=seed, arm=arm, phase=phase, iter=it,
               train_nll=float(model.objective()),
               train_rmse=float(np.sqrt(np.mean((mu - y_tr) ** 2))),
               cond=rep["cond"], max_overlap=rep["max_overlap"],
               merge_trigger=int(merge_trigger(rep["cond"], rep["max_overlap"])))
    if extra:
        row.update(extra)
    return row


def apply_move(model, arm: str, rep: dict, rng: np.random.Generator) -> bool:
    """Apply one merge move in place. Returns False when no colliding pair is available."""
    pairs = rep["top_pairs"]
    if not pairs:
        return False
    tally = {}
    for i, j, ov in pairs:
        tally[int(i)] = tally.get(int(i), 0.0) + float(ov)
        tally[int(j)] = tally.get(int(j), 0.0) + float(ov)
    c = max(tally, key=lambda u: (tally[u], -u))  # colliding unit with the larger overlap
    W = model.inducing_windows()
    M, dd = W.shape
    d1 = dd - 1
    s = np.array([width(model, j) for j in range(M)])
    others = [k for k in range(M) if k != c]
    if arm in ("merge_respawn", "forced_reject"):
        U = W[others, :d1]
        norms = np.linalg.norm(U, axis=1)
        Un = U / norms[:, None]
        cands = rng.normal(size=(N_CAND, d1))
        cands /= np.linalg.norm(cands, axis=1, keepdims=True)
        cover = np.max(np.abs(cands @ Un.T), axis=1)  # least covered: smallest max |cos|
        direction = cands[int(np.argmin(cover))] * float(np.mean(norms))
        new_s = float(np.clip(np.median(s[others]), S_MIN, S_MAX))
        model.set_window_unit(c, direction, max(float(W[c, -1]), A_MIN + 1e-6), new_s)
        return True
    if arm == "merge_random":
        # Merge then add a unit at random: the colliding unit is removed and one new unit with
        # a uniformly random direction (no coverage selection) takes its place.
        U = W[others, :d1]
        norms = np.linalg.norm(U, axis=1)
        u = rng.normal(size=d1)
        direction = u / np.linalg.norm(u) * float(np.mean(norms))
        new_s = float(np.clip(np.median(s[others]), S_MIN, S_MAX))
        model.set_window_unit(c, direction, max(float(W[c, -1]), A_MIN + 1e-6), new_s)
        return True
    if arm == "merge_split":
        w = max(others, key=lambda k: (s[k], -k))  # widest remaining unit
        half = float(np.clip(s[w] / np.sqrt(2.0), S_MIN, S_MAX))
        delta = SPLIT_OFFSET * s[w]
        a_w = float(W[w, -1])
        direction = W[w, :d1].copy()
        model.set_window_unit(w, direction, max(a_w - delta, A_MIN + 1e-6), half)
        model.set_window_unit(c, direction, max(a_w + delta, A_MIN + 1e-6), half)
        return True
    raise ValueError(arm)


def attempt(model, arm: str, rep: dict, rng: np.random.Generator, force_reject: bool):
    """One deferred-acceptance decision (matched control, then the moved run)."""
    # Raw (untransformed) snapshots: the transformed vector is not exactly invertible, so a
    # rollback through it would not reproduce the control path (backlog 2026-11-30).
    snap = model.raw_opt_params()
    model.optimize(iters=CHUNK)                     # control: no-move chunk
    ctrl_obj = float(model.objective())
    ctrl_vec = model.raw_opt_params()
    model.set_raw_opt_params(snap)
    moved = apply_move(model, arm if arm != "forced_reject" else "merge_respawn", rep, rng)
    mov_obj = np.inf
    if moved:
        model.optimize(iters=CHUNK)
        mov_obj = float(model.objective())
    accept = bool(moved and not force_reject and mov_obj < ctrl_obj)
    restore_obj_err = 0.0
    if not accept:
        model.set_raw_opt_params(ctrl_vec)           # restore the control path, bit for bit
        restore_obj_err = abs(float(model.objective()) - ctrl_obj)
    return dict(moved=int(moved), accepted=int(accept), ctrl_obj=ctrl_obj,
                mov_obj=mov_obj, restore_obj_err=restore_obj_err)


def run_arm(case: str, seed: int, arm: str, rep: int | None = None):
    """One run. If ``rep`` is given, the pre-move vector is jittered by EPS with the
    replicate's seed, so the arms of one replicate share the same starting point."""
    M, model, data = build(case, seed)
    rng = np.random.default_rng(seed + 1000 if rep is None else 100_000 * seed + rep)
    rows = []
    trace = []
    model.optimize(iters=PRE_ITERS)
    if rep is not None:
        v = model.opt_params()
        model.set_opt_params(v + EPS * np.random.default_rng(10_000 + rep).normal(size=v.shape))
    rows.append(state_row(model, data, case, seed, arm, "pre_move", PRE_ITERS, dict(M=M)))
    n_fire = n_att = n_acc = 0
    restore_err = 0.0
    it = 0
    while it < POST_ITERS:
        if arm != "no_move" and it % CHECK_EVERY == 0:
            rep = model.redundancy_report(top_n=5, overlap_thresh=COLLAPSE_OVERLAP,
                                          cond_thresh=KAPPA_MAX)
            fire = merge_trigger(rep["cond"], rep["max_overlap"])
            n_fire += int(fire)
            if fire or arm == "forced_reject":
                info = attempt(model, arm, rep, rng, force_reject=(arm == "forced_reject"))
                n_att += int(info["moved"])
                n_acc += info["accepted"]
                restore_err = max(restore_err, info["restore_obj_err"])
                it += CHUNK
                trace.append(float(model.objective()))
                continue
        model.optimize(iters=CHUNK)
        it += CHUNK
        trace.append(float(model.objective()))
    rows.append(state_row(model, data, case, seed, arm, "final", it, dict(
        M=M, triggers=n_fire, attempts=n_att, accepts=n_acc,
        restore_obj_err=restore_err)))
    return rows, trace


def noise_floor(case: str, seed: int, eps: float, reps: int):
    """Final NLL of the no-move arm after a jitter of size eps on the pre-move vector.

    eps = 0 is the optimiser-vector round trip alone (what the rollback does). The spread
    over replicates is the chaos floor against which 1-nat gates must be read.
    """
    finals = []
    for rep in range(reps):
        M, model, _ = build(case, seed)
        model.optimize(iters=PRE_ITERS)
        v = model.opt_params()
        jitter = eps * np.random.default_rng(10_000 + rep).normal(size=v.shape)
        model.set_opt_params(v + jitter)
        for _ in range(POST_ITERS // CHUNK):
            model.optimize(iters=CHUNK)
        finals.append(float(model.objective()))
    return finals


def replicate_main():
    """Paired replicate study: every arm sees the same REPS jittered starts per seed."""
    out = HERE / "phase2_replicates.csv"
    rows = []
    for case in CASES:
        for arm in ARMS:
            for seed in SEEDS:
                for rep in range(REPS):
                    r, _ = run_arm(case, seed, arm, rep=rep)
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
          f"{'better':>9}{'att/acc':>9}")
    for case in CASES:
        base = {k: v["train_nll"] for k, v in final.items() if k[0] == case and k[1] == "no_move"}
        for arm in ARMS:
            keys = [(case, arm, s, rep) for s in SEEDS for rep in range(REPS)]
            vals = np.array([final[k]["train_nll"] for k in keys])
            diffs = np.array([final[k]["train_nll"] - base[(k[0], "no_move", k[2], k[3])]
                              for k in keys])
            att = sum(final[k]["attempts"] for k in keys)
            acc = sum(final[k]["accepts"] for k in keys)
            better = int(np.sum(diffs < 0))
            print(f"{case:<24}{arm:<15}{np.median(vals):>11.2f}"
                  f"{np.median(diffs):>+12.2f} (mean {np.mean(diffs):+.2f})"
                  f"{f'{better}/24':>9}{f'{att}/{acc}':>9}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "phase2_merge.csv"))
    ap.add_argument("--floor", action="store_true",
                    help="write the optimiser noise-floor table instead of the arm comparison")
    ap.add_argument("--replicates", action="store_true",
                    help="paired replicate study (REPS jittered starts per seed and arm)")
    args = ap.parse_args()
    if args.floor:
        floor_main()
        return
    if args.replicates:
        replicate_main()
        return

    rows = []
    traces = {}
    for case in CASES:
        for arm in ARMS:
            for seed in SEEDS:
                r, tr = run_arm(case, seed, arm)
                rows.extend(r)
                traces[(case, arm, seed)] = tr

    fields = ["case", "arm", "seed", "M", "phase", "iter", "train_nll", "train_rmse", "cond",
              "max_overlap", "merge_trigger", "triggers", "attempts", "accepts",
              "restore_obj_err"]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    finals = {(r["case"], r["arm"], r["seed"]): r for r in rows if r["phase"] == "final"}
    print(f"wrote {len(rows)} rows to {args.out}")
    print(f"{'case':<24}{'arm':<15}{'NLL seeds 7/13/29':<34}{'median':>9}"
          f"{'att/acc':>9}{'max restore err':>17}")
    for case in CASES:
        for arm in ARMS:
            vals = [finals[(case, arm, s)]["train_nll"] for s in SEEDS]
            att = sum(finals[(case, arm, s)]["attempts"] for s in SEEDS)
            acc = sum(finals[(case, arm, s)]["accepts"] for s in SEEDS)
            err = max(finals[(case, arm, s)]["restore_obj_err"] for s in SEEDS)
            print(f"{case:<24}{arm:<15}"
                  f"{' / '.join(f'{v:.2f}' for v in vals):<34}{np.median(vals):>9.2f}"
                  f"{f'{att}/{acc}':>9}{err:>17.2e}")

    # Rollback check: forced_reject trajectory against no_move, chunk by chunk.
    for c in CASES:
        diffs = [np.max(np.abs(np.array(traces[(c, "forced_reject", s)]) -
                               np.array(traces[(c, "no_move", s)]))) for s in SEEDS]
        print(f"rollback trajectory max |dNLL| {c}: "
              + " / ".join(f"{d:.2e}" for d in diffs))


def floor_main():
    out = HERE / "phase2_noise_floor.csv"
    rows = []
    for case in ("spgp1d_clean", "spgp1d_planted_dups"):
        for seed in SEEDS:
            for eps, reps in ((0.0, 1), (1e-9, 8)):
                for rep, val in enumerate(noise_floor(case, seed, eps, reps)):
                    rows.append(dict(case=case, seed=seed, eps=eps, rep=rep, final_nll=val))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "seed", "eps", "rep", "final_nll"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
    for case in ("spgp1d_clean", "spgp1d_planted_dups"):
        for seed in SEEDS:
            sub = [r["final_nll"] for r in rows if r["case"] == case and r["seed"] == seed
                   and r["eps"] == 1e-9]
            base = [r["final_nll"] for r in rows if r["case"] == case and r["seed"] == seed
                    and r["eps"] == 0.0][0]
            print(f"{case:<22} seed {seed:>2}: round trip {base:8.2f} | jitter 1e-9 "
                  f"min {min(sub):8.2f} max {max(sub):8.2f} spread {max(sub) - min(sub):6.2f}")


if __name__ == "__main__":
    main()
