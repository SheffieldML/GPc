"""CIP-0067 Phase 0: does the current CSvgp need a pivoted active set?

Build from the repository root, after `make RELEASE=1 svgp`:

    g++ -std=c++17 -O2 -DNDEBUG -DGPC_CHECKS=0 -I. \
        cip/cip0067/experiments/phase0_svgp.cpp \
        $(ls C*.o ndl*.o) -lopenblas -lgfortran -o /tmp/phase0_svgp

Then: python phase0_baseline.py --problem grow1d --bin /tmp/phase0_svgp

N=50,000, RBF, Gaussian noise, fixed Z, one thread. Arms:

  sod<n>        exact GP on n random points from the poor start; predictions
                from those points only
  sod1000+pass  sod1000 parameters, then the collapsed optimal q on all data
  poor>csvgp    unmodified CSvgp (LQ step) from the poor start
  sod>csvgp-gram, sod>csvgp-lq   the same from the sod1000 parameters
  sod>csvgp-piv  as sod>csvgp-lq, with Z pruned once by pivoted Cholesky at the
                sod1000 parameters
  sod>csvgp-piv+pass  its parameters, then the collapsed optimal q on all data
  sod>active-v  prototype active set, holding q(v) (Python; time not comparable)

gap: log marginal likelihood at the best parameters found minus that at the
learned ones (nats). kl: mean KL to the predictive density of the GP at the true
parameters, millinats per test point. Both use a low-rank reference whose
residual variance is checked (column res, relative to the noise variance).
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prototype"))
import active_set_svgp as proto
from active_set_svgp import chol, tri


def sqd(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0.0)


def rbf(A, B, th):
    return np.exp(th[0] - 0.5 * sqd(A, B) * np.exp(-2 * th[1]))


proto.rbf = rbf  # the prototype uses 1-D inputs


def greedy(X, th, tol, cap):
    """Pivoted Cholesky over the rows of X; returns pivots."""
    v = np.exp(th[0])
    d = np.full(len(X), v)
    V = np.zeros((cap, len(X)))
    p = []
    for m in range(cap):
        i = int(np.argmax(d))
        if d[i] <= tol * v:
            break
        V[m] = (rbf(X[i:i + 1], X, th)[0] - V[:m, i] @ V[:m]) / np.sqrt(d[i])
        d = np.maximum(d - V[m] ** 2, 0)
        d[i] = 0
        p.append(i)
    return np.array(p)


def collapsed(th, X, Y, Z, Xs=None):
    """Low-rank log marginal likelihood (DTC), residual trace, predictions."""
    s2 = np.exp(th[2])
    L = chol(rbf(Z, Z, th) + 1e-12 * np.exp(th[0]) * np.eye(len(Z)))
    M = len(Z)
    G, b, q = np.eye(M), np.zeros(M), 0.0
    for i in range(0, len(X), 5000):
        A = tri(L, rbf(Z, X[i:i + 5000], th)) / np.sqrt(s2)
        G += A @ A.T
        b += A @ Y[i:i + 5000]
        q += (A * A).sum() * s2
    LB = chol(G)
    c = tri(LB, b) / np.sqrt(s2)
    N = len(X)
    f = (-0.5 * N * np.log(2 * np.pi * s2) - np.log(np.diag(LB)).sum()
         - 0.5 * (Y @ Y) / s2 + 0.5 * c @ c)
    res = max(np.exp(th[0]) - q / N, 0.0) / s2
    if Xs is None:
        return f, res
    As = tri(L, rbf(Z, Xs, th))
    Bs = tri(LB, As)
    var = np.exp(th[0]) - (As * As).sum(0) + (Bs * Bs).sum(0) + s2
    return f, res, (Bs.T @ c, var)


def reference(th, X, Y, grid, Xs=None, cap=900):
    return collapsed(th, X, Y, grid[greedy(grid, th, 1e-10, cap)], Xs)


def nlml(th, D2, Y):
    K = np.exp(th[0] - 0.5 * D2 * np.exp(-2 * th[1]))
    n = len(Y)
    try:
        L = chol(K + np.exp(th[2]) * np.eye(n))
    except np.linalg.LinAlgError:
        return 1e10, np.zeros(3)
    Ki = cho_solve((L, True), np.eye(n))
    a = Ki @ Y
    W = np.outer(a, a) - Ki
    WK = W * K
    g = 0.5 * np.array([WK.sum(), (WK * D2).sum() * np.exp(-2 * th[1]), np.exp(th[2]) * np.trace(W)])
    return 0.5 * Y @ a + np.log(np.diag(L)).sum() + 0.5 * n * np.log(2 * np.pi), -g


def sod(X, Y, th0):
    D2 = sqd(X, X)
    return minimize(nlml, th0, args=(D2, Y), jac=True, method="L-BFGS-B",
                    bounds=[(-12, 12)] * 3, options=dict(maxiter=100)).x


def exact_pred(th, X, Y, Xs):
    L = chol(rbf(X, X, th) + np.exp(th[2]) * np.eye(len(X)))
    A = tri(L, rbf(X, Xs, th))
    return A.T @ tri(L, Y), np.exp(th[0]) - (A * A).sum(0) + np.exp(th[2])


def kl(o, p):
    return 1e3 * np.mean(0.5 * (np.log(p[1] / o[1]) + (o[1] + (o[0] - p[0]) ** 2) / p[1] - 1))


def csvgp(binary, X, Y, Z, Xs, th, lq, seed, steps, batch, gamma=0.1, gdecay=1.0):
    with tempfile.TemporaryDirectory() as d:
        for n, A in (("X", X), ("Y", Y), ("Z", Z), ("Xs", Xs)):
            np.asfortranarray(A).ravel("F").tofile(os.path.join(d, n))
        # log inverse width moves twice as fast as log lengthscale
        args = [binary, d, len(X), X.shape[1], len(Z), len(Xs), repr(float(np.exp(th[1]))),
                repr(float(np.exp(th[0]))), repr(float(np.exp(th[2]))), steps, batch, 0.02,
                repr(0.1 ** (1 / steps)), gamma, int(lq), seed, repr(gdecay)]
        out = subprocess.run([str(a) for a in args], capture_output=True, text=True).stdout
        line = [l for l in out.splitlines() if l.startswith(("RESULT", "FAILED"))]
        if not line or line[0].startswith("FAILED"):
            return None, (line or ["FAILED no output"])[0]
        v = [float(x) for x in line[0].split()[1:]]
        pred = (np.fromfile(os.path.join(d, "mu")), np.fromfile(os.path.join(d, "s2")))
        return (np.log([v[1], v[0], v[2]]), pred, v[3]), "jitter %d/%d (max %.1e) cond %.1e" % (
            v[4], steps, v[5], v[6])


PROBLEMS = {  # input dim, true lengthscale, poor start, Z per axis, reference grid per axis
    "grow1d": (1, 0.3, 0.03, 60, 3000),
    "shrink1d": (1, 0.05, 1.0, 60, 3000),
    "grow2d": (2, 0.4, 0.05, 12, 60),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", choices=PROBLEMS, required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 1.0, 5.0])
    ap.add_argument("--datasets", type=int, default=2)
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=100)
    a = ap.parse_args()
    dim, ltrue, l0, mz, mg = PROBLEMS[a.problem]

    def lattice(k):
        g = np.linspace(0, 1, k)
        return g[:, None] if dim == 1 else np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)

    Z, grid = lattice(mz), lattice(mg)
    for sd in a.noise:
        for ds in range(a.datasets):
            rng = np.random.default_rng(ds)
            X = rng.random((a.n, dim))
            Xs = rng.random((1000, dim))
            tt = np.array([0.0, np.log(ltrue), 2 * np.log(sd)])
            G = grid[greedy(grid, tt, 1e-10, 900)]
            Lg = chol(rbf(G, G, tt) + 1e-12 * np.eye(len(G)))
            w = tri(Lg, np.eye(len(G))).T @ rng.standard_normal(len(G))
            Y = np.concatenate([rbf(X[i:i + 5000], G, tt) @ w for i in range(0, a.n, 5000)])
            Y = Y + sd * rng.standard_normal(a.n)
            th0 = np.array([0.0, np.log(l0), 2 * np.log(sd) + np.log(3)])
            _, _, oracle = reference(tt, X, Y, grid, Xs)
            rows = []

            def add(name, th, pred, sec, note=""):
                f, res = reference(th, X, Y, grid)
                rows.append((name, f, res, kl(oracle, pred), np.exp(th[1]), sec, note))

            perm = rng.permutation(a.n)
            for n in (500, 1000, 2000):
                i = perm[:n]
                t = time.time()
                th = sod(X[i], Y[i], th0)
                t = time.time() - t
                add("sod%d" % n, th, exact_pred(th, X[i], Y[i], Xs), t)
                if n == 1000:
                    start, ts = th, t
            t = time.time()
            Zp = Z[greedy(Z, start, 1e-6, len(Z))]
            tp = time.time() - t
            t = time.time()
            _, _, p = collapsed(start, X, Y, Zp, Xs)
            add("sod1000+pass", start, p, ts + tp + time.time() - t, "M %d" % len(Zp))
            for name, th, zz, lq, extra in (
                    ("poor>csvgp", th0, Z, 1, 0.0), ("sod>csvgp-gram", start, Z, 0, ts),
                    ("sod>csvgp-lq", start, Z, 1, ts), ("sod>csvgp-piv", start, Zp, 1, ts + tp)):
                r, note = csvgp(a.bin, X, Y, zz, Xs, th, lq, ds + 1, a.steps, a.batch)
                if r is None:
                    rows.append((name, np.nan, 0, np.nan, np.nan, 0, note))
                else:
                    add(name, r[0], r[1], r[2] + extra, "M %d " % len(zz) + note)
                    if name == "sod>csvgp-piv":
                        t = time.time()
                        zq = Z[greedy(Z, r[0], 1e-6, len(Z))]
                        _, _, p = collapsed(r[0], X, Y, zq, Xs)
                        add(name + "+pass", r[0], p, r[2] + extra + time.time() - t, "M %d" % len(zq))
            t = time.time()
            try:
                ths, sizes, (r, m, S) = proto.train(X, Y, Z, start, "v", seed=ds + 1, B=a.batch,
                                                    steps=a.steps, return_state=True)
                L = chol(rbf(Z[r], Z[r], ths[-1]))
                A = tri(L, rbf(Z[r], Xs, ths[-1]))
                Sv = tri(L, tri(L, S).T)
                pred = (A.T @ tri(L, m), np.exp(ths[-1][0]) - (A * A).sum(0)
                        + np.einsum("ib,ij,jb->b", A, Sv, A) + np.exp(ths[-1][2]))
                add("sod>active-v", ths[-1], pred, time.time() - t + ts, "r %d" % sizes[-1])
            except np.linalg.LinAlgError as ex:
                rows.append(("sod>active-v", np.nan, 0, np.nan, np.nan, 0, "FAILED %s" % ex))
            top = max([reference(tt, X, Y, grid)[0]] + [r[1] for r in rows if np.isfinite(r[1])])
            for name, f, res, k, ell, sec, note in rows:
                print("%s sd=%g ds%d %-18s gap %9.2f kl %9.3f l=%.3f sec %6.1f res %.0e %s" % (
                    a.problem, sd, ds, name, top - f, k, ell, sec, res, note), flush=True)


if __name__ == "__main__":
    main()
