#!/usr/bin/env python3
"""CIP-0049 Phase 3: merge moves on SVGP with paired replicates.

Arms (whitened transfer, CRN minibatch deferred acceptance):

* ``no_move`` — matched control
* ``merge_respawn`` — replace colliding unit along least-covered direction
* ``merge_split`` — replace colliding + widest with halves (s/√2, a ± 0.59 s)

Paired design: 8 jittered starts per seed; the same jitter is used for every arm.
Gate score is −ELBO (nats, lower better). Per seed, median paired Δ(arm − no_move)
must be ≤ +1, or the CIP reports failure. Stuck rescue: on ``spgp1d_clean``, the
merge arm median beats ``no_move`` on at least two seeds, or the CIP reports no rescue.

Run from the repo root::

    PYTHONPATH=python python/.venv/bin/python \\
        cip/cip0049/experiments/phase3_merge_moves.py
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
CHUNK = 20
# Full-batch Adam matches the Phase 0 stuck regime: with B=32, κ stays ~10^3 on
# these cases and the merge trigger never fires. CRN scoring still applies
# (each step's objectiveEstimate is the batch ELBO; here B=N).
PRE_ITERS_CLEAN = 160
PRE_ITERS_PLANTED = 1
POST_ITERS = 200
ADAM_LR = 0.02
BATCH_SIZE = -1
SEEDS = (7, 13, 29)
N_REPS = 8
JITTER = 1e-3
PLANT_NOISE = 1e-3
N_CAND = 256
S_MIN, S_MAX = 0.051, 0.99
A_MIN = 0.05
SPLIT_OFFSET = 0.59

CASE_M = {
    "spgp1d_clean": 12,
    "spgp1d_planted_dups": 12,
    "synth_4d_planted_dups": 16,
}
CASES = tuple(CASE_M.keys())
ARMS = ("no_move", "merge_respawn", "merge_split")


def load_case(name: str, seed: int):
    base = name.replace("_planted_dups", "_clean")
    if base == "spgp1d_clean":
        return _t1.load_spgp1d(seed)
    if base == "synth_4d_clean":
        return _t1.make_synth(4, seed)
    raise ValueError(name)


def merge_trigger(cond: float, max_overlap: float) -> bool:
    return bool(cond > KAPPA_MAX and max_overlap >= TAU_MERGE)


def colliding_unit(rep: dict) -> int | None:
    pairs = rep.get("top_pairs") or []
    if not pairs:
        return None
    tally: dict[int, float] = {}
    for i, j, ov in pairs:
        tally[int(i)] = tally.get(int(i), 0.0) + float(ov)
        tally[int(j)] = tally.get(int(j), 0.0) + float(ov)
    return max(tally, key=lambda u: (tally[u], -u))


def build(case: str, seed: int, jitter_rng: np.random.Generator):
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
    if "planted" in case:
        W = np.asarray(model.layer_inducing_windows(0))
        widths = np.asarray(model.layer_window_widths(0))
        d1 = W.shape[1] - 1
        noise = PLANT_NOISE * np.random.default_rng(seed).normal(size=d1)
        model.set_layer_window_unit(
            0, 1, W[0, :d1] + noise, float(W[0, -1]), float(widths[0])
        )
    # Paired jitter: same draw for every arm of this (case, seed, replicate).
    W = np.asarray(model.layer_inducing_windows(0))
    widths = np.asarray(model.layer_window_widths(0))
    M, dd = W.shape
    d1 = dd - 1
    for m in range(M):
        direction = W[m, :d1] + JITTER * jitter_rng.normal(size=d1)
        a = max(float(W[m, -1]) + JITTER * float(jitter_rng.normal()), A_MIN + 1e-6)
        s = float(np.clip(widths[m] + JITTER * float(jitter_rng.normal()), S_MIN, S_MAX))
        model.set_layer_window_unit(0, m, direction, a, s)
    return model, (X_tr, y_tr, X_te, y_te)


def apply_merge_respawn(model, rep: dict, rng: np.random.Generator) -> bool:
    c = colliding_unit(rep)
    if c is None:
        return False
    W = np.asarray(model.layer_inducing_windows(0))
    widths = np.asarray(model.layer_window_widths(0))
    M, dd = W.shape
    d1 = dd - 1
    others = [k for k in range(M) if k != c]
    U = W[others, :d1]
    norms = np.linalg.norm(U, axis=1)
    Un = U / np.maximum(norms[:, None], 1e-12)
    cands = rng.normal(size=(N_CAND, d1))
    cands /= np.linalg.norm(cands, axis=1, keepdims=True)
    cover = np.max(np.abs(cands @ Un.T), axis=1)
    direction = cands[int(np.argmin(cover))] * float(np.mean(norms))
    new_s = float(np.clip(np.median(widths[others]), S_MIN, S_MAX))
    model.set_layer_window_unit(0, c, direction, max(float(W[c, -1]), A_MIN + 1e-6), new_s)
    model.reset_layer_unit_whitened_prior(0, c)
    return True


def apply_merge_split(model, rep: dict) -> bool:
    """Replace colliding unit and widest remaining unit with parent halves."""
    c = colliding_unit(rep)
    if c is None:
        return False
    W = np.asarray(model.layer_inducing_windows(0))
    widths = np.asarray(model.layer_window_widths(0))
    M, dd = W.shape
    d1 = dd - 1
    others = [k for k in range(M) if k != c]
    w = max(others, key=lambda k: (float(widths[k]), -k))
    direction = W[w, :d1].copy()
    a = float(W[w, -1])
    s = float(widths[w])
    s_half = float(np.clip(s / np.sqrt(2.0), S_MIN, S_MAX))
    da = SPLIT_OFFSET * s
    a1 = max(a + da, A_MIN + 1e-6)
    a2 = max(a - da, A_MIN + 1e-6)
    # Windows first (updates K_uu), then whitened halves from parent parameters.
    model.set_layer_window_unit(0, c, direction, a1, s_half)
    model.set_layer_window_unit(0, w, direction, a2, s_half)
    model.copy_layer_unit_whitened(0, c, w, 0.5)
    model.copy_layer_unit_whitened(0, w, w, 0.5)
    return True


def optimize_kw(**extra):
    kw = dict(adam_lr=ADAM_LR, batch_size=BATCH_SIZE, seed=0)
    kw.update(extra)
    return kw


def optimize_chunk_score(model) -> float:
    scores: list[float] = []

    def cb(ev):
        scores.append(float(ev.objective))

    model.optimize(iters=CHUNK, callback=cb, **optimize_kw())
    return float(np.sum(scores))


def snap_max_abs_diff(a: dict, b: dict) -> float:
    return float(
        max(
            np.max(np.abs(a["raw_params"] - b["raw_params"])),
            np.max(np.abs(a["adam_m"] - b["adam_m"])),
            np.max(np.abs(a["adam_v"] - b["adam_v"])),
            abs(a["adam_step"] - b["adam_step"]),
            abs(a["schedule_cursor"] - b["schedule_cursor"]),
            0.0 if a["rng_state"] == b["rng_state"] else 1.0,
            0.0 if list(a["schedule_order"]) == list(b["schedule_order"]) else 1.0,
        )
    )


def apply_move(model, arm: str, rep: dict, rng: np.random.Generator) -> bool:
    if arm == "merge_respawn":
        return apply_merge_respawn(model, rep, rng)
    if arm == "merge_split":
        return apply_merge_split(model, rep)
    return False


def attempt(model, arm: str, rep: dict, rng: np.random.Generator):
    snap = model.optimizer_snapshot()
    ctrl_score = optimize_chunk_score(model)
    ctrl = model.optimizer_snapshot()
    model.restore_optimizer_snapshot(snap)
    moved = apply_move(model, arm, rep, rng)
    mov_score = -np.inf
    if moved:
        mov_score = optimize_chunk_score(model)
    accept = bool(moved and mov_score > ctrl_score)
    restore_err = 0.0
    if not accept:
        model.restore_optimizer_snapshot(ctrl)
        restore_err = snap_max_abs_diff(model.optimizer_snapshot(), ctrl)
    return dict(
        moved=int(moved),
        accepted=int(accept),
        ctrl_score=ctrl_score,
        mov_score=mov_score,
        restore_err=restore_err,
    )


def run_arm(case: str, seed: int, rep_id: int, arm: str):
    jitter_rng = np.random.default_rng(seed * 10_000 + rep_id * 17 + 3)
    model, _ = build(case, seed, jitter_rng)
    move_rng = np.random.default_rng(seed * 1000 + rep_id * 31 + 7)
    pre = PRE_ITERS_PLANTED if "planted" in case else PRE_ITERS_CLEAN
    model.optimize(iters=pre, **optimize_kw(seed=seed + rep_id))
    n_fire = n_att = n_acc = 0
    restore_err = 0.0
    it = 0
    while it < POST_ITERS:
        if arm != "no_move" and it % CHECK_EVERY == 0:
            rep = model.layer_redundancy_report(
                0, top_n=5, overlap_thresh=COLLAPSE_OVERLAP, cond_thresh=KAPPA_MAX
            )
            fire = merge_trigger(rep["cond"], rep["max_overlap"])
            n_fire += int(fire)
            # Planted: also attempt at the first check so the duplicate is exercised
            # if κ has already dipped after the single warm-up step.
            if fire or ("planted" in case and it == 0):
                info = attempt(model, arm, rep, move_rng)
                n_att += int(info["moved"])
                n_acc += info["accepted"]
                restore_err = max(restore_err, info["restore_err"])
                it += CHUNK
                continue
        model.optimize(iters=CHUNK, **optimize_kw(seed=seed + rep_id))
        it += CHUNK
    rep = model.layer_redundancy_report(
        0, top_n=3, overlap_thresh=COLLAPSE_OVERLAP, cond_thresh=KAPPA_MAX
    )
    elbo = float(model.elbo())
    return dict(
        case=case,
        seed=seed,
        rep=rep_id,
        arm=arm,
        # NLL-like score for the paired gate (lower better).
        neg_elbo=-elbo,
        full_elbo_diag=elbo,
        cond=rep["cond"],
        max_overlap=rep["max_overlap"],
        triggers=n_fire,
        attempts=n_att,
        accepts=n_acc,
        restore_err=restore_err,
        adam_step=int(model.optimizer_steps),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("phase3_log.csv")))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.quick else SEEDS
    cases = CASES[:1] if args.quick else CASES
    n_reps = 2 if args.quick else N_REPS

    rows = []
    for case in cases:
        for seed in seeds:
            for rep_id in range(n_reps):
                for arm in ARMS:
                    rows.append(run_arm(case, seed, rep_id, arm))
                    print(
                        f"{case} seed={seed} rep={rep_id} {arm}: "
                        f"neg_elbo={rows[-1]['neg_elbo']:.3f} "
                        f"accepts={rows[-1]['accepts']} triggers={rows[-1]['triggers']}",
                        flush=True,
                    )

    fields = [
        "case",
        "seed",
        "rep",
        "arm",
        "neg_elbo",
        "full_elbo_diag",
        "cond",
        "max_overlap",
        "triggers",
        "attempts",
        "accepts",
        "restore_err",
        "adam_step",
    ]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.out}")

    ok_pair = True
    print("\nPaired gate (median Δ neg_elbo ≤ +1 nat per seed):")
    for case in cases:
        for arm in ("merge_respawn", "merge_split"):
            for seed in seeds:
                deltas = []
                for rep_id in range(n_reps):
                    ctrl = next(
                        r["neg_elbo"]
                        for r in rows
                        if r["case"] == case
                        and r["seed"] == seed
                        and r["rep"] == rep_id
                        and r["arm"] == "no_move"
                    )
                    mov = next(
                        r["neg_elbo"]
                        for r in rows
                        if r["case"] == case
                        and r["seed"] == seed
                        and r["rep"] == rep_id
                        and r["arm"] == arm
                    )
                    deltas.append(mov - ctrl)
                med = float(np.median(deltas))
                ok = med <= 1.0 + 1e-9
                ok_pair = ok_pair and ok
                print(
                    f"  {case} {arm} seed={seed}: median_Δ={med:+.3f}  "
                    f"{'PASS' if ok else 'FAIL'}"
                )

    print("\nStuck rescue (spgp1d_clean: merge median better than no_move):")
    rescued_seeds = set()
    if "spgp1d_clean" in cases:
        for arm in ("merge_respawn", "merge_split"):
            for seed in seeds:
                deltas = []
                for rep_id in range(n_reps):
                    ctrl = next(
                        r["neg_elbo"]
                        for r in rows
                        if r["case"] == "spgp1d_clean"
                        and r["seed"] == seed
                        and r["rep"] == rep_id
                        and r["arm"] == "no_move"
                    )
                    mov = next(
                        r["neg_elbo"]
                        for r in rows
                        if r["case"] == "spgp1d_clean"
                        and r["seed"] == seed
                        and r["rep"] == rep_id
                        and r["arm"] == arm
                    )
                    deltas.append(mov - ctrl)
                med = float(np.median(deltas))
                if med < -1e-9:
                    rescued_seeds.add(seed)
                print(f"  {arm} seed={seed}: median_Δ={med:+.3f}")
    n_rescue = len(rescued_seeds)
    rescue_ok = n_rescue >= 2 or "spgp1d_clean" not in cases
    print(
        f"  rescued seeds={sorted(rescued_seeds)} "
        f"({'PASS' if rescue_ok else 'NO RESCUE (report in CIP)'})"
    )

    print(f"\nOverall paired: {'PASS' if ok_pair else 'FAIL'}")
    print(f"Stuck rescue: {'PASS' if rescue_ok else 'NOT MET'}")
    # Paired gate is hard; rescue miss is a documented CIP outcome, not a harness abort.
    sys.exit(0 if ok_pair or args.quick else 1)


if __name__ == "__main__":
    main()
