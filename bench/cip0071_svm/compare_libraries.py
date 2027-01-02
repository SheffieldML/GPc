"""CIP-0071: gpc.SVM against SVC, LIBSVM itself and Intel's scikit-learn extension.

    python compare_libraries.py time THREADS Q N [N ...]   # RBF kernel, synthetic data
    python compare_libraries.py digits THREADS             # real data: odd against even digits
    python compare_libraries.py kernels THREADS            # ARD and linear kernels

Needs scikit-learn, scikit-learn-intelex (x86 only) and libsvm-official. Times are
elapsed seconds, the best of interleaved repeats, because CPU time would hide the gain
from threads: run it on an idle machine, one command at a time. A row is an error, not
a result, if the objectives differ or a fit does not converge.
"""
import os
import sys
import time
import warnings

THREADS = int(sys.argv[2])
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = str(THREADS)
import daal4py
import numpy as np
from libsvm import svmutil
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import SVC, LinearSVC
from sklearnex.svm import SVC as IntelSVC

import gpc
from compare_svc import check, data, dual

daal4py.daalinit(THREADS)
warnings.simplefilter("error", ConvergenceWarning)
warnings.simplefilter("error", RuntimeWarning)


def race(fits, budget=12.0):
    """Best elapsed time for each, and its result; at least two interleaved repeats."""
    best, result, spent, k = {}, {}, 0.0, 0
    while k < 2 or (spent < budget and k < 7):
        for name, fit in fits.items():
            t = time.perf_counter()
            r = fit()
            t = time.perf_counter() - t
            spent += t
            if t < best.get(name, np.inf):
                best[name], result[name] = t, r
        k += 1
    return best, result


def dual_sklearn(m, X):
    f = m.decision_function(X[m.support_])
    return dual(m.dual_coef_[0], f, float(np.ravel(m.intercept_)[0]))


def dual_libsvm(m, X, gamma):
    """LIBSVM's Python model does not hold the objective, so evaluate it."""
    Z = X[np.array(m.sv_indices[:m.l]) - 1]
    b = np.array(m.sv_coef[0][:m.l])
    n = (Z**2).sum(1)
    K = np.exp(-gamma * np.maximum(n[:, None] + n - 2 * Z @ Z.T, 0))
    return 0.5 * b @ K @ b - np.abs(b).sum()


HEADER = ("problem                     |  fit: gpc     SVC  LIBSVM   Intel | gpc/SVC /LIBSVM  /Intel"
          " | predict: gpc     SVC   Intel | gpc/SVC  /Intel |   SV  d_obj")


def compare(name, X, y, Xt, ell, C):
    """LIBSVM's conversion of X to its sparse format is not timed."""
    gamma = 0.5 / ell**2
    k = gpc.kern.RBF(X.shape[1], variance=1.0, lengthscale=ell)
    problem = svmutil.svm_problem(y, X)
    param = f"-q -s 0 -t 2 -c {C} -g {gamma} -m 200 -e 0.001"
    t, m = race({
        "gpc": lambda: gpc.SVM(X, y, kernel=k, C=C).fit(),
        "SVC": lambda: SVC(C=C, gamma=gamma).fit(X, y),
        "LIBSVM": lambda: svmutil.svm_train(problem, svmutil.svm_parameter(param)),
        "Intel": lambda: IntelSVC(C=C, gamma=gamma).fit(X, y)})
    ref = dual_sklearn(m["SVC"], X)
    d = max(check("gpc.SVM and SVC", m["gpc"].dual_objective_, ref),
            check("LIBSVM and SVC", dual_libsvm(m["LIBSVM"], X, gamma), ref),
            check("Intel and SVC", dual_sklearn(m["Intel"], X), ref))
    p, f = race({n: (lambda n=n: np.ravel(m[n].decision_function(Xt)))
                 for n in ("gpc", "SVC", "Intel")}, 2.0)
    assert max(np.abs(f[n] - f["SVC"]).max() for n in f) < 2e-2
    print(f"{name:27s} | {t['gpc']:9.4f} {t['SVC']:7.4f} {t['LIBSVM']:7.4f} {t['Intel']:7.4f} | "
          f"{t['gpc']/t['SVC']:7.2f} {t['gpc']/t['LIBSVM']:7.2f} {t['gpc']/t['Intel']:7.2f} | "
          f"{p['gpc']:12.4f} {p['SVC']:7.4f} {p['Intel']:7.4f} | "
          f"{p['gpc']/p['SVC']:7.2f} {p['gpc']/p['Intel']:7.2f} | "
          f"{len(m['gpc'].support_):4d} {d:6.0e}", flush=True)


def run_time(q, sizes):
    print(HEADER)
    for n in sizes:
        for noise, C in ((0.0, 1.0), (0.2, 1.0), (0.2, 10.0)):
            X, y = data(n, q, noise)
            Xt, _ = data(2000, q, noise, seed=1)
            compare(f"N={n} q={q} noise={noise} C={C:g}", X, y, Xt, 0.7 * np.sqrt(q), C)


def run_digits():
    """scikit-learn's own copy of the digits, 1,797 images of 64 pixels."""
    X, d = load_digits(return_X_y=True)
    X, y = X / 16, np.where(d % 2, 1.0, -1.0)
    print(HEADER)
    for C in (1.0, 10.0):
        compare(f"digits N={len(X)} q=64 C={C:g}", X, y, X, 2.0, C)


def run_kernels():
    X, y = data(3000, 20, 0.2)
    ell = 0.7 * np.sqrt(20)
    ard = gpc.kern.RBF(20, lengthscale=ell, ARD=True)
    # Equal input scales make ARD the same as a plain RBF; read off which one.
    r2 = ((X[0] - X[1])**2).sum()
    K = ard.K(X[:2])
    gamma = -np.log(K[0, 1] / K[0, 0]) / r2
    iso = gpc.kern.RBF(20, lengthscale=np.sqrt(0.5 / gamma))
    t, m = race({"gpc ARD": lambda: gpc.SVM(X, y, kernel=ard).fit(),
                 "gpc RBF": lambda: gpc.SVM(X, y, kernel=iso).fit(),
                 "SVC": lambda: SVC(gamma=gamma).fit(X, y)}, 4.0)
    ref = dual_sklearn(m["SVC"], X)
    for n in ("gpc ARD", "gpc RBF"):
        check(n, m[n].dual_objective_, ref)
    print("ARD with equal scales, N=3000 q=20:", ", ".join(f"{n} {v:.4f}" for n, v in t.items()))
    r = np.random.default_rng(0)
    for n in (1000, 3000):
        X = r.standard_normal((n, 20))
        y = np.where(X[:, :5].sum(1) + r.standard_normal(n) > 0, 1.0, -1.0)
        t, m = race({"gpc": lambda: gpc.SVM(X, y, kernel=gpc.kern.Linear(20)).fit(),
                     "SVC": lambda: SVC(kernel="linear").fit(X, y)}, 4.0)
        check("linear", m["gpc"].dual_objective_, dual_sklearn(m["SVC"], X))
        # LinearSVC visits points in random order, and its time varies about threefold with
        # the seed, so take the median over seeds: the best would be a lucky one. It also
        # penalises the intercept, so compare its accuracy, not its objective.
        ts = []
        for seed in range(25):
            t0 = time.perf_counter()
            m["LinearSVC"] = LinearSVC(loss="hinge", max_iter=1000000, random_state=seed).fit(X, y)
            ts.append(time.perf_counter() - t0)
        t["LinearSVC"] = np.median(ts)
        print(f"linear, N={n} q=20:", ", ".join(
            f"{k} {v:.4f} (training accuracy {np.mean(m[k].predict(X) == y):.3f})"
            for k, v in t.items()), f"; LinearSVC over seeds {min(ts):.4f} to {max(ts):.4f}", flush=True)


if __name__ == "__main__":
    print("python compare_libraries.py", *sys.argv[1:])
    if sys.argv[1] == "time":
        run_time(int(sys.argv[3]), [int(a) for a in sys.argv[4:]])
    else:
        {"digits": run_digits, "kernels": run_kernels}[sys.argv[1]]()
    print()
