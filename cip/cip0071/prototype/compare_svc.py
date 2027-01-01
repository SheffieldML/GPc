"""CIP-0071 prototype: compare the GPc-kernel SVM with scikit-learn's SVC.

python compare_svc.py LIB check            # solutions, small problems
python compare_svc.py LIB time Q N [N ...]  # timings, one thread; time-element adds element-wise rows
"""
import ctypes as ct
import os
import sys
import time

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from sklearn.svm import SVC

D = np.ctypeslib.ndpointer(np.float64)
lib = ct.CDLL(sys.argv[1])
c, i = ct.c_double, ct.c_int
lib.gpc_svm_fit.argtypes = [D, i, i, D, i, c, c, c, c, c, i, i, D, ct.POINTER(c), D]
lib.gpc_svm_decision.argtypes = [D, i, D, i, i, D, c, i, c, c, D]
STATS = "iters rows entries rowSec swaps swapSec totalSec obj gap shrinks".split()


def data(n, q, noise, seed=0):
    """Smooth boundary on a few inputs; `noise` is the fraction of labels flipped."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, q))
    w = r.standard_normal((min(q, 5), 3))
    f = np.sin(X[:, : w.shape[0]] @ w).sum(1)
    y = np.where(f > 0, 1.0, -1.0)
    y[r.random(n) < noise] *= -1
    return X, y


def fit(X, y, ell, C=1.0, tol=1e-3, cache=200.0, shrink=1, fast=1, kern=0):
    n, q = X.shape
    a, st, rho = np.empty(n), np.empty(len(STATS)), c()
    xf = np.asfortranarray(X).ravel("F")
    t = time.perf_counter()
    rc = lib.gpc_svm_fit(xf, n, q, y, kern, 1.0, ell, C, tol, cache, shrink, fast, a, ct.byref(rho), st)
    t = time.perf_counter() - t
    assert rc == 0
    return a, rho.value, dict(zip(STATS, st)), t


def decide(Xt, X, y, a, rho, ell, kern=0):
    sv = a > 0
    f = np.empty(len(Xt))
    t = time.perf_counter()
    rc = lib.gpc_svm_decision(Xt.ravel("F"), len(Xt), X[sv].ravel("F"), int(sv.sum()), X.shape[1],
                              (a * y)[sv], rho, kern, 1.0, ell, f)
    assert rc == 0
    return f, time.perf_counter() - t


def gram_times(X, v, ell, kern=0):
    """K v, in numpy, independent of both libraries."""
    out = np.empty(len(X))
    s = (X**2).sum(1)
    for b in range(0, len(X), 1000):
        r2 = np.maximum(s[b:b + 1000, None] + s - 2 * X[b:b + 1000] @ X.T, 0)
        if kern == 0:
            out[b:b + 1000] = np.exp(-0.5 * r2 / ell**2) @ v
        else:
            r = np.sqrt(3 * r2) / ell
            out[b:b + 1000] = ((1 + r) * np.exp(-r)) @ v
    return out


def quality(X, y, a, C, ell, kern=0):
    """Dual objective (minimised) and KKT violation, evaluated independently."""
    G = y * gram_times(X, a * y, ell, kern) - 1
    up = np.where(y > 0, a < C, a > 0)
    low = np.where(y > 0, a > 0, a < C)
    return 0.5 * (a @ (G - 1)), (-y * G)[up].max() - (-y * G)[low].min()


def svc_alpha(m, n):
    a = np.zeros(n)
    a[m.support_] = np.abs(m.dual_coef_[0])
    return a


def check():
    worst = 0.0
    print(f"{'problem':42s} {'obj gpc':>14s} {'obj svc':>14s} {'rel diff':>9s} {'KKT gpc':>8s} {'KKT svc':>8s} {'max|df|':>8s} {'iters':>12s}")
    for kern in (0, 1):
        for n, q, noise in ((500, 2, 0.0), (1500, 2, 0.2), (1500, 20, 0.1), (1500, 100, 0.0)):
            for C in (0.1, 1.0, 100.0):
                X, y = data(n, q, noise)
                ell = np.sqrt(q / 2)
                Xt = data(300, q, 0, 1)[0]
                if kern == 0:
                    m = SVC(C=C, gamma=0.5 / ell**2, tol=1e-3).fit(X, y)
                    fs = m.decision_function(Xt)
                else:  # Matern is not in SVC: precomputed matrix
                    def k32(A, B):
                        r2 = np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * A @ B.T, 0)
                        r = np.sqrt(3 * r2) / ell
                        return (1 + r) * np.exp(-r)
                    m = SVC(C=C, kernel="precomputed", tol=1e-3).fit(k32(X, X), y)
                    fs = m.decision_function(k32(Xt, X))
                os_, ks = quality(X, y, svc_alpha(m, n), C, ell, kern)
                ref = None
                for name, kw in (("", {}), (" no shrink", dict(shrink=0)), (" tiny cache", dict(cache=0.001)), (" element", dict(fast=0))):
                    a, rho, st, _ = fit(X, y, ell, C, kern=kern, **kw)
                    f, _ = decide(Xt, X, y, a, rho, ell, kern)
                    o, kk = quality(X, y, a, C, ell, kern)
                    rel = abs(o - os_) / abs(os_)
                    worst = max(worst, rel)
                    assert abs(a @ y) < 1e-8 * max(1, a.sum()) and a.min() >= 0 and a.max() <= C
                    print(f"{'rbf' if kern == 0 else 'm32'} n={n} q={q} flip={noise} C={C}{name:12s}".ljust(42),
                          f"{o:14.6f} {os_:14.6f} {rel:9.1e} {kk:8.1e} {ks:8.1e} {np.abs(f - fs).max():8.1e} {int(st['iters']):6d}/{int(np.ravel(m.n_iter_)[0])}")
    print("worst relative objective difference", worst)


def timing(q, ns, slow):
    """CPU seconds (one thread), best of repeats, interleaved so that load affects both."""
    cpu = time.process_time
    print(f"{'n':>6s} {'q':>4s} {'flip':>4s} {'C':>4s} | {'svc':>7s} {'gpc':>7s} {'ratio':>5s} {'element':>7s} | {'it svc':>6s} {'it gpc':>6s} {'nSV':>5s} {'rows%':>6s} {'rowSec':>6s} {'swapS':>6s} | {'obj rel':>8s} | {'pred svc':>8s} {'pred gpc':>8s}")
    for n in ns:
        for noise, C in ((0.0, 1.0), (0.2, 1.0), (0.2, 10.0)):
            X, y = data(n, q, noise)
            Xt = data(1000, q, 0, 1)[0]
            ell = np.sqrt(q / 2)
            ts = tg = tps = tpg = 1e9
            for _ in range(7 if n <= 2000 else 3 if n <= 5000 else 2):
                m = SVC(C=C, gamma=0.5 / ell**2, tol=1e-3, cache_size=200)
                t = cpu(); m.fit(X, y); ts = min(ts, cpu() - t)
                t = cpu(); a, rho, s, _ = fit(X, y, ell, C); t = cpu() - t
                if t < tg: tg, st = t, s
                t = cpu(); m.decision_function(Xt); tps = min(tps, cpu() - t)
                t = cpu(); decide(Xt, X, y, a, rho, ell); tpg = min(tpg, cpu() - t)
            te = float("nan")
            if slow:
                t = cpu(); fit(X, y, ell, C, fast=0); te = cpu() - t
            sv = m.support_
            G = m.decision_function(X[sv]) - m.intercept_[0]
            os_ = 0.5 * (m.dual_coef_[0] @ G) - np.abs(m.dual_coef_).sum()
            print(f"{n:6d} {q:4d} {noise:4.1f} {C:4.0f} | {ts:7.3f} {tg:7.3f} {tg / ts:5.2f} {te:7.3f} | {int(np.ravel(m.n_iter_)[0]):6d} {int(st['iters']):6d} {int((a > 0).sum()):5d} {100 * st['entries'] / n**2:6.1f} {st['rowSec']:6.3f} {st['swapSec']:6.3f} | {abs(st['obj'] - os_) / abs(os_):8.1e} | {tps:8.4f} {tpg:8.4f}", flush=True)


if sys.argv[2] == "check":
    check()
else:
    timing(int(sys.argv[3]), [int(v) for v in sys.argv[4:]], sys.argv[2] == "time-element")
