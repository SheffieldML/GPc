#!/usr/bin/env python3
"""CIP-0049 Phase 2: stochastic deferred acceptance on single-layer weight-space CSvgp.

Arms:

* ``no_move`` — matched control trajectory.
* ``forced_reject`` — attempt merge_respawn at every check, always roll back.
  Restoration gate: after reject, the snapshot matches the control snapshot
  bit for bit on the same model.
* ``merge_respawn_whitened`` / ``merge_respawn_unwhitened`` — transfer-rule
  comparison under deferred acceptance.

Accept/reject uses the **sum of minibatch ELBO estimates over the k-step
chunk** under common random numbers (restored Adam schedule). Full-data
``elbo()`` is not used in the move loop (CIP-0049 decision-rule amendment).

Run from the repo root::

    PYTHONPATH=python python/.venv/bin/python \\
        cip/cip0049/experiments/phase2_deferred_accept.py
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
# Phase 0: planted duplicates clear within one check interval under Adam. Warm the
# optimiser with one step, then start checks immediately so the transfer arms see
# the planted trigger.
PRE_ITERS = 1
POST_ITERS = 80
ADAM_LR = 0.02
# Minibatch size so the CRN decision score is genuinely SVI (N=200 on both cases).
BATCH_SIZE = 32
SEEDS = (7, 13, 29)
PLANT_NOISE = 1e-3
N_CAND = 256
S_MIN, S_MAX = 0.051, 0.99
A_MIN = 0.05

CASE_M = {
    "spgp1d_planted_dups": 12,
    "synth_4d_planted_dups": 16,
}
CASES = tuple(CASE_M.keys())
ARMS = (
    "no_move",
    "forced_reject",
    "merge_respawn_whitened",
    "merge_respawn_unwhitened",
)


def load_case(name: str, seed: int):
    base = name.replace("_planted_dups", "_clean")
    if base == "spgp1d_clean":
        return _t1.load_spgp1d(seed)
    if base == "synth_4d_clean":
        return _t1.make_synth(4, seed)
    raise ValueError(name)


def merge_trigger(cond: float, max_overlap: float) -> bool:
    return bool(cond > KAPPA_MAX and max_overlap >= TAU_MERGE)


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
    W = np.asarray(model.layer_inducing_windows(0))
    widths = np.asarray(model.layer_window_widths(0))
    d1 = W.shape[1] - 1
    noise = PLANT_NOISE * np.random.default_rng(seed).normal(size=d1)
    model.set_layer_window_unit(0, 1, W[0, :d1] + noise, float(W[0, -1]), float(widths[0]))
    return model, (X_tr, y_tr, X_te, y_te)


def apply_merge_respawn(model, rep: dict, rng: np.random.Generator, transfer: str) -> bool:
    pairs = rep["top_pairs"]
    if not pairs:
        return False
    tally = {}
    for i, j, ov in pairs:
        tally[int(i)] = tally.get(int(i), 0.0) + float(ov)
        tally[int(j)] = tally.get(int(j), 0.0) + float(ov)
    c = max(tally, key=lambda u: (tally[u], -u))
    mu = None
    cov = None
    if transfer == "unwhitened":
        mu = np.asarray(model.layer_q_mean(0)).copy()
        cov = np.asarray(model.layer_q_cov(0, 0)).copy()
    W = np.asarray(model.layer_inducing_windows(0))
    widths = np.asarray(model.layer_window_widths(0))
    M, dd = W.shape
    d1 = dd - 1
    others = [k for k in range(M) if k != c]
    U = W[others, :d1]
    norms = np.linalg.norm(U, axis=1)
    Un = U / norms[:, None]
    cands = rng.normal(size=(N_CAND, d1))
    cands /= np.linalg.norm(cands, axis=1, keepdims=True)
    cover = np.max(np.abs(cands @ Un.T), axis=1)
    direction = cands[int(np.argmin(cover))] * float(np.mean(norms))
    new_s = float(np.clip(np.median(widths[others]), S_MIN, S_MAX))
    model.set_layer_window_unit(0, c, direction, max(float(W[c, -1]), A_MIN + 1e-6), new_s)
    if transfer == "whitened":
        model.reset_layer_unit_whitened_prior(0, c)
    elif transfer == "unwhitened":
        model.set_layer_q(0, mu, cov)
    return True


def optimize_kw(**extra):
    """Shared Adam / minibatch kwargs for training and CRN scoring."""
    kw = dict(adam_lr=ADAM_LR, batch_size=BATCH_SIZE, seed=0)
    kw.update(extra)
    return kw


def optimize_chunk_score(model) -> float:
    """Sum of minibatch ELBO estimates over CHUNK Adam steps (CRN decision score)."""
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


def attempt(model, arm: str, rep: dict, rng: np.random.Generator):
    snap = model.optimizer_snapshot()
    ctrl_score = optimize_chunk_score(model)
    ctrl = model.optimizer_snapshot()
    model.restore_optimizer_snapshot(snap)
    transfer = "whitened" if "whitened" in arm else "unwhitened"
    moved = apply_merge_respawn(model, rep, rng, transfer)
    mov_score = -np.inf
    if moved:
        mov_score = optimize_chunk_score(model)
    force_reject = arm == "forced_reject"
    accept = bool(moved and not force_reject and mov_score > ctrl_score)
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


def run_arm(case: str, seed: int, arm: str):
    model, _ = build(case, seed)
    rng = np.random.default_rng(seed + 1000)
    model.optimize(iters=PRE_ITERS, **optimize_kw(seed=seed))
    rows = []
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
            # forced_reject always attempts (restoration gate). Merge arms also
            # attempt at the first check so the planted state is exercised even
            # if κ has already dipped below KAPPA_MAX after the warm-up step.
            if fire or arm == "forced_reject" or (arm.startswith("merge_") and it == 0):
                info = attempt(model, arm, rep, rng)
                n_att += int(info["moved"])
                n_acc += info["accepted"]
                restore_err = max(restore_err, info["restore_err"])
                it += CHUNK
                continue
        model.optimize(iters=CHUNK, **optimize_kw(seed=seed))
        it += CHUNK
    rep = model.layer_redundancy_report(
        0, top_n=3, overlap_thresh=COLLAPSE_OVERLAP, cond_thresh=KAPPA_MAX
    )
    rows.append(
        dict(
            case=case,
            seed=seed,
            arm=arm,
            # Diagnostic only — not the accept score.
            full_elbo_diag=float(model.elbo()),
            cond=rep["cond"],
            max_overlap=rep["max_overlap"],
            triggers=n_fire,
            attempts=n_att,
            accepts=n_acc,
            restore_err=restore_err,
            adam_step=int(model.optimizer_steps),
        )
    )
    return rows, model.optimizer_snapshot()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("phase2_log.csv")))
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.quick else SEEDS
    cases = CASES[:1] if args.quick else CASES

    rows = []
    snaps = {}
    for case in cases:
        for arm in ARMS:
            for seed in seeds:
                r, snap = run_arm(case, seed, arm)
                rows.extend(r)
                snaps[(case, seed, arm)] = snap

    fields = [
        "case",
        "seed",
        "arm",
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
    print(f"wrote {len(rows)} rows to {args.out}")

    # Restoration gate: forced_reject == no_move bit for bit (matched seeds).
    ok_restore = True
    print("\nRestoration gate (forced_reject == no_move):")
    for case in cases:
        for seed in seeds:
            a = snaps[(case, seed, "no_move")]
            b = snaps[(case, seed, "forced_reject")]
            same = snap_max_abs_diff(a, b) == 0.0
            ok_restore = ok_restore and same
            print(f"  {case} seed={seed}: {'PASS' if same else 'FAIL'}")

    # Transfer gate: whitened not worse than unwhitened (diag full ELBO; not decision).
    print("\nTransfer gate (whitened full_elbo_diag >= unwhitened on every seed):")
    ok_transfer = True
    for case in cases:
        for seed in seeds:
            w = next(
                r["full_elbo_diag"]
                for r in rows
                if r["case"] == case
                and r["seed"] == seed
                and r["arm"] == "merge_respawn_whitened"
            )
            u = next(
                r["full_elbo_diag"]
                for r in rows
                if r["case"] == case
                and r["seed"] == seed
                and r["arm"] == "merge_respawn_unwhitened"
            )
            ok = w + 1e-9 >= u
            ok_transfer = ok_transfer and ok
            print(f"  {case} seed={seed}: whitened={w:.3f} unwhitened={u:.3f}  {'PASS' if ok else 'FAIL'}")

    print(f"\nOverall restore: {'PASS' if ok_restore else 'FAIL'}")
    print(f"Overall transfer: {'PASS' if ok_transfer else 'FAIL'}")
    sys.exit(0 if (ok_restore and ok_transfer) or args.quick else 1)


if __name__ == "__main__":
    main()
