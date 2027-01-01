"""CIP-0071: gpc.SVM against scikit-learn's SVC, and against gpc.IVM.

    python compare_svc.py time Q N [N ...]   # training and prediction, SVM and SVC
    python compare_svc.py compound Q N       # RBF + Matern 3/2 + White, which SVC needs precomputed
    python compare_svc.py ivm Q N            # accuracy and time, same kernel and data

One thread. Times are CPU seconds, the best of interleaved repeats, so that other work
on the machine matters less. A row is an error, not a result, if the objectives differ.
"""
import os
import sys
import time

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from sklearn.svm import SVC

import gpc


def data(n, q, noise, seed=0):
    """Smooth boundary on up to five inputs, with a fraction `noise` of labels flipped."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, q))
    w = np.random.default_rng(99).standard_normal((min(q, 5), 3))
    y = np.where(np.sin(X[:, : w.shape[0]] @ w).sum(1) > 0, 1.0, -1.0)
    y[r.random(n) < noise] *= -1
    return X, y


def cpu(f):
    t = time.process_time()
    out = f()
    return out, time.process_time() - t


def dual(b, f, intercept):
    """Dual objective from the signed dual variables and the decision values there."""
    return 0.5 * b @ (f - intercept) - np.abs(b).sum()


def race(fits, budget=6.0):
    """Best CPU time for each; repeats are interleaved and their number adapts to N."""
    best, model, spent, k = [np.inf] * len(fits), [None] * len(fits), 0.0, 0
    while k < 2 or (spent < budget and k < 9):
        for i, fit in enumerate(fits):
            m, t = cpu(fit)
            spent += t
            if t < best[i]:
                best[i], model[i] = t, m
        k += 1
    return best, model


def check(name, a, b, tol=2e-5):
    rel = abs(a - b) / abs(b)
    if not rel <= tol:
        raise SystemExit(f"{name}: objectives differ ({a} and {b}); no time reported")
    return rel


def run_time(q, sizes):
    print("     N    q noise  C   gpc fit   SVC fit ratio  gpc pred  SVC pred ratio    SV  iters(gpc/SVC)  d_obj")
    ell = 0.7 * np.sqrt(q)
    for n in sizes:
        for noise, C in ((0.0, 1.0), (0.2, 1.0), (0.2, 10.0)):
            X, y = data(n, q, noise)
            Xt, _ = data(2000, q, noise, seed=1)
            k = gpc.kern.RBF(q, variance=1.0, lengthscale=ell)
            (tg, ts), (g, s) = race([
                lambda: gpc.SVM(X, y, kernel=k, C=C).fit(),
                lambda: SVC(C=C, gamma=0.5 / ell**2).fit(X, y)])
            sv = s.support_
            rel = check("gpc.SVM and SVC", g.dual_objective_,
                        dual(s.dual_coef_[0], s.decision_function(X[sv]), s.intercept_[0]))
            (pg, ps), (fg, fs) = race([lambda: g.decision_function(Xt),
                                       lambda: s.decision_function(Xt)], 1.0)
            assert np.abs(fg - fs).max() < 2e-2
            print(f"{n:6d} {q:4d} {noise:5.1f} {C:3.0f} {tg:9.3f} {ts:9.3f} {tg/ts:5.2f} "
                  f"{pg:9.4f} {ps:9.4f} {pg/ps:5.2f} {len(g.support_):5d} "
                  f"{g.n_iter_:7d}/{int(s.n_iter_[0]):<7d} {rel:.0e}", flush=True)


def run_compound(q, n):
    X, y = data(n, q, 0.2)
    ell = 0.7 * np.sqrt(q)
    k = (gpc.kern.RBF(q, variance=0.6, lengthscale=ell)
         + gpc.kern.Matern32(q, variance=0.3, lengthscale=2 * ell) + gpc.kern.White(q, variance=0.1))
    K = k.K(X)

    def precomputed():
        return SVC(C=1.0, kernel="precomputed").fit(k.K(X), y)

    (tg, ts), (g, s) = race([lambda: gpc.SVM(X, y, kernel=k).fit(), precomputed])
    b = s.dual_coef_[0]
    rel = check("compound", g.dual_objective_,
                0.5 * b @ K[np.ix_(s.support_, s.support_)] @ b - np.abs(b).sum())
    print(f"compound N={n} q={q}: gpc {tg:.3f} s, SVC with precomputed K {ts:.3f} s "
          f"(ratio {tg/ts:.2f}), d_obj {rel:.0e}")


def run_ivm(q, n):
    """Kernel parameters are not learnt: both use gpc.IVM's defaults, an RBF with unit
    variance and lengthscale (the IVM adds White). C is chosen on held-out data, as a user
    would have to. Test labels are clean, so the error is against the true boundary."""
    Xv, _ = data(2000, q, 0.0, seed=2)
    Xt, yt = data(5000, q, 0.0, seed=3)
    for noise in (0.0, 0.1):
        X, y = data(n, q, noise)
        yv = data(2000, q, noise, seed=2)[1]
        k = gpc.kern.RBF(q, variance=1.0, lengthscale=1.0)
        grid = []
        for C in (0.1, 1.0, 10.0):
            m, t = cpu(lambda: gpc.SVM(X, y, kernel=k, C=C).fit())
            grid.append((np.mean(m.predict(Xv) != yv), C, m, t))
        _, C, m, t = min(grid, key=lambda g: g[:2])
        e, tp = cpu(lambda: np.mean(m.predict(Xt) != yt))
        print(f"N={n} q={q}, {noise:.0%} of training labels flipped")
        print(f"  gpc.SVM C={C:<4g}           fit {t:6.3f} s (all three C: {sum(g[3] for g in grid):.3f} s)  "
              f"predict {tp:.3f} s  error {e:.3f}  {len(m.support_)} support vectors")
        for crit in ("entropy", "random"):
            for M in (50, 200, 500):
                def fit():
                    v = gpc.IVM(X, y, num_active=M, select_crit=crit)
                    v.select_points()
                    return v

                v, t = cpu(fit)
                p, tp = cpu(lambda: v.predict_proba(Xt)[:, 0])
                print(f"  gpc.IVM {crit:7s} M={M:<4d}  fit {t:6.3f} s  predict {tp:.3f} s  "
                      f"error {np.mean(np.where(p > 0.5, 1, -1) != yt):.3f}", flush=True)


if __name__ == "__main__":
    mode, q, sizes = sys.argv[1], int(sys.argv[2]), [int(a) for a in sys.argv[3:]]
    if mode == "time":
        run_time(q, sizes)
    else:
        {"compound": run_compound, "ivm": run_ivm}[mode](q, *sizes)
