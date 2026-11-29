#!/usr/bin/env python3
"""CIP-0045 Phase 1: Reproduce Table 1 (one-layer MLP kernel, plain vs odd windows).

Runs collapsed DTCVAR via GPc's C++ SparseGPRegression (inducing='weightspace',
learn_window_widths=True) with plain (M), odd (M), and plain (2M) across seeds
7, 13, 29 on four datasets:
  - spgp1d   (d=1,  M=10, 2M=20) from examples/spgp1d.csv
  - synth_4d (d=4,  M=16, 2M=32) synthetic nonlinear ridge function
  - oil_11d  (d=11, M=24, 2M=48) from examples/oilTrain.svml (predict col 12 from cols 1..11)
  - synth_16d(d=16, M=24, 2M=48) synthetic nonlinear ridge function
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "python"))

import gpc  # noqa: E402


SEEDS = (7, 13, 29)


def load_spgp1d(seed: int):
    data = np.loadtxt(REPO_ROOT / "examples" / "spgp1d.csv", delimiter=",", comments="#")
    X = data[:, :-1]
    y = data[:, -1:]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    X_tr, y_tr = X[:200], y[:200]
    X_te, y_te = X[200:], y[200:]
    return standardise(X_tr, y_tr, X_te, y_te)


def load_oil11d(seed: int):
    rows = []
    with open(REPO_ROOT / "examples" / "oilTrain.svml", "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if not parts:
                continue
            feats = np.zeros(12, dtype=float)
            for tok in parts[1:]:
                idx_s, val_s = tok.split(":")
                feats[int(idx_s) - 1] = float(val_s)
            rows.append(feats)
    arr = np.asarray(rows, dtype=float)
    X = arr[:, :11]
    y = arr[:, 11:12]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    X_tr, y_tr = X[:200], y[:200]
    X_te, y_te = X[200:400], y[200:400]
    return standardise(X_tr, y_tr, X_te, y_te)


def make_synth(d: int, seed: int, n_tr: int = 200, n_te: int = 200):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_tr + n_te, d))
    # Smooth nonlinear ridge target (sum of 3 erf/tanh ridges + noise).
    w_rng = np.random.default_rng(1000 + d)
    W = w_rng.normal(size=(3, d))
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    b = np.array([0.4, -0.5, 0.2])
    c = np.array([1.2, -0.9, 0.7])
    z = X @ W.T + b[None, :]
    f = (np.tanh(1.5 * z) @ c)[:, None]
    y = f + 0.15 * rng.normal(size=f.shape)
    return standardise(X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:])


def standardise(X_tr, y_tr, X_te, y_te):
    xm, xs = X_tr.mean(axis=0, keepdims=True), X_tr.std(axis=0, keepdims=True) + 1e-12
    ym, ys = y_tr.mean(axis=0, keepdims=True), y_tr.std(axis=0, keepdims=True) + 1e-12
    return (X_tr - xm) / xs, (y_tr - ym) / ys, (X_te - xm) / xs, (y_te - ym) / ys


def run_one(X_tr, y_tr, X_te, y_te, M: int, odd: bool, seed: int, iters: int = 120):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_tr), size=M, replace=False)
    Z = X_tr[idx].copy()
    m = gpc.SparseGPRegression(
        X_tr,
        y_tr,
        Z,
        kernel="mlp",
        approx="dtcvar",
        inducing="weightspace",
        learn_window_widths=True,
        odd_parity=odd,
    )
    m.optimize(iters=iters)
    train_nll = float(m.objective())
    mu, var = m.predict(X_te)
    var = np.maximum(var, 1e-12)
    rmse = float(np.sqrt(np.mean((mu - y_te) ** 2)))
    test_nll = float(0.5 * np.mean(np.log(2.0 * math.pi * var) + ((y_te - mu) ** 2) / var))
    return train_nll, rmse, test_nll


def main():
    specs = [
        ("spgp1d", 1, 10, load_spgp1d),
        ("synth_4d", 4, 16, lambda s: make_synth(4, s)),
        ("oil_11d", 11, 24, load_oil11d),
        ("synth_16d", 16, 24, lambda s: make_synth(16, s)),
    ]
    print("| Dataset (d) | Method | Train NLL | Test RMSE | Test NLL |")
    print("| --- | --- | ---: | ---: | ---: |")
    for name, d, M, loader in specs:
        for label, m_val, odd in [
            (f"plain, M={M}", M, False),
            (f"odd, M={M}", M, True),
            (f"plain, M={2 * M}", 2 * M, False),
        ]:
            tr_nlls, rmses, te_nlls = [], [], []
            for seed in SEEDS:
                X_tr, y_tr, X_te, y_te = loader(seed)
                tr, rm, te = run_one(X_tr, y_tr, X_te, y_te, m_val, odd, seed)
                tr_nlls.append(tr)
                rmses.append(rm)
                te_nlls.append(te)
            print(
                f"| `{name}` ({d}) | {label} | "
                f"{np.median(tr_nlls):.2f} | {np.median(rmses):.4f} | {np.median(te_nlls):.3f} |"
            )


if __name__ == "__main__":
    main()
