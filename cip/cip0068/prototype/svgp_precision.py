"""Prototype for CIP-0068: does single precision matter in minibatch SVGP?

    python svgp_precision.py check    analytic against numerical gradients
    python svgp_precision.py train    train at each precision and compare

Whitened SVGP with a Gaussian likelihood and fixed Z: natural-gradient steps on
q(v), then Adam on the log kernel parameters and noise with q(v) held. Precision
is set by stage. Every run on a problem sees the same minibatches except "seed 2",
which is double precision with different ones: the yardstick for what matters.
One thread per process. This is not GPc code and says nothing about GPU speed.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

from multiprocessing import Pool

import numpy as np
from scipy.linalg import cholesky, qr, solve_triangular

D, S = np.float64, np.float32
# kernel K_uf, solves, products, factor of K_uu, factor of q's precision, LQ step?
CONFIGS = {
    "double": (D, D, D, D, D, False),
    "solve": (D, S, D, D, D, False),
    "solve+product": (D, S, S, D, D, False),
    "kernel+solve+product": (S, S, S, D, D, False),
    "same, LQ step": (S, S, S, D, D, True),
    "all": (S, S, S, S, S, False),
    "all, LQ step": (S, S, S, S, S, True),
}
NOISE, JITTER = (1.0, 0.1, 0.01), (1e-4, 1e-6, 1e-8)


def tri(L, B, trans=0):
    return solve_triangular(L, B, lower=True, trans=trans, check_finite=False)


def chol(K):
    return cholesky(K, lower=True, check_finite=False)


def sqdist(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0)


def data(problem, sd, N=50000):
    """Random-feature draw from an RBF GP: X, Y, Z, test inputs, true parameters."""
    r = np.random.default_rng(5)
    if problem == "1d":
        d, ell, Z = 1, 0.05, np.linspace(0, 1, 60)[:, None]
    else:
        g = np.linspace(0, 1, 10)
        d, ell, Z = 2, 0.3, np.array([(a, b) for a in g for b in g])
    X, Xs = r.random((N, d)), r.random((1000, d))
    W = r.standard_normal((1000, d)) / ell
    b, w = 2 * np.pi * r.random(1000), r.standard_normal(1000) * np.sqrt(2 / 1000)
    f = np.concatenate([np.cos(x @ W.T + b) @ w for x in np.array_split(X, 20)])
    return X, f + sd * r.standard_normal(N), Z, Xs, np.array([0.0, np.log(ell), 2 * np.log(sd)])


def train(problem, sd, jitter, config, seed, steps=1500, B=1000, lr=0.02, check_at=None):
    """Returns log(variance, lengthscale, noise variance) and predictive mean, variance."""
    kt, st, pt, ft, qt, lq = CONFIGS[config]
    X, Y, Z, Xs, truth = data(problem, sd)
    N, M, c = len(X), len(Z), len(X) / B
    Xk, Zk, Ys = X.astype(kt), Z.astype(kt), Y.astype(st)
    D2z, eye = sqdist(Z, Z), np.eye(M)
    theta = truth + 0.3
    r = np.random.default_rng(seed)
    m, R = np.zeros(M, qt), np.eye(M, dtype=qt)  # q(v) has mean m, precision R R'
    a1 = a2 = np.zeros(3)
    for i in range(steps):
        s2, ell, beta = np.exp(theta[0]), np.exp(theta[1]), np.exp(-theta[2])
        K0 = np.exp(-0.5 * D2z / ell ** 2)
        L = chol((K0 + jitter * eye).astype(ft))
        Ls = L.astype(st)

        def features(j):
            d2 = sqdist(Zk, Xk[j])
            K = np.exp(d2 * kt(-0.5 / ell ** 2))
            return d2, K, tri(Ls, K.astype(st)) * st(np.sqrt(s2))

        # Natural-gradient step on q(v)
        j = r.integers(0, N, B)
        A = features(j)[2]
        g = 0.02 if i > 200 else 0.1
        res = (Ys[j] - A.T @ m.astype(st)).astype(qt)
        if lq:
            W = np.hstack([qt(np.sqrt(1 - g)) * R, qt(np.sqrt(g)) * eye.astype(qt),
                           qt(np.sqrt(g * c * beta)) * A.astype(qt)])
            T = qr(W.T, mode="r", check_finite=False)[0][:M].T
            R = T * np.sign(np.diag(T))
        else:
            Ap = A.astype(pt)
            R = chol(qt(1 - g) * (R @ R.T) + (qt(g) * eye).astype(qt)
                     + ((Ap @ Ap.T) * pt(g * c * beta)).astype(qt))
        h = qt(g) * (qt(c * beta) * (A.astype(qt) @ res) - m)
        m = (m + tri(R, tri(R, h), 1)).astype(qt)

        # Gradient for the kernel parameters and noise, q(v) held
        j = r.integers(0, N, B)
        d2, K, A = features(j)
        ms, Rs = m.astype(st), R.astype(st)
        H = tri(L, tri(L, (K0 * D2z / ell ** 2).astype(ft)).T)
        P = np.tril(H)
        P[np.diag_indices(M)] *= ft(0.5)
        dA = (tri(Ls, (K * d2 * kt(1 / ell ** 2)).astype(st)) * st(np.sqrt(s2))
              - (P.astype(pt) @ A.astype(pt)).astype(st))
        U, dU = tri(Rs, A), tri(Rs, dA)
        e = Ys[j] - A.T @ ms
        var = st(s2) - (A * A).sum(0) + (U * U).sum(0)
        q = c / N * np.array([
            beta * float((e * (A.T @ ms)).sum() * 0.5 - 0.5 * var.sum()),
            beta * float((e * (dA.T @ ms)).sum() + (A * dA).sum() - (U * dU).sum()),
            -0.5 * B + 0.5 * beta * float((e * e + var).sum())])

        if i == check_at:
            def objective(t):
                v, l, b = np.exp(t[0]), np.exp(t[1]), np.exp(-t[2])
                A_ = tri(chol(np.exp(-0.5 * D2z / l ** 2) + jitter * eye),
                         np.exp(-0.5 * sqdist(Z, X[j]) / l ** 2)) * np.sqrt(v)
                U_, e_ = tri(R, A_), Y[j] - A_.T @ m
                return c / N * (0.5 * B * np.log(b / (2 * np.pi)) - 0.5 * b * (
                    e_ @ e_ + B * v - (A_ * A_).sum() + (U_ * U_).sum()))
            E = 1e-5 * np.eye(3)
            return q, np.array([(objective(theta + x) - objective(theta - x)) / 2e-5 for x in E])

        a1, a2 = 0.9 * a1 + 0.1 * q, 0.999 * a2 + 0.001 * q * q
        theta = theta + lr * (1 - 0.95 * i / steps) * (a1 / (1 - 0.9 ** (i + 1))) / (
            np.sqrt(a2 / (1 - 0.999 ** (i + 1))) + 1e-8)
        if not np.isfinite(theta).all():
            raise np.linalg.LinAlgError("not finite")
    # Predict in double
    s2, ell = np.exp(theta[0]), np.exp(theta[1])
    A = tri(chol(np.exp(-0.5 * D2z / ell ** 2) + jitter * eye),
            np.exp(-0.5 * sqdist(Z, Xs) / ell ** 2)) * np.sqrt(s2)
    U = tri(R.astype(D), A)
    return theta, A.T @ m.astype(D), s2 - (A * A).sum(0) + (U * U).sum(0) + np.exp(theta[2])


def job(a):
    try:
        return a, train(*a)
    except (np.linalg.LinAlgError, ValueError):  # not positive definite, or not finite
        return a, None


def kl(o, p):
    """Mean KL between predictive marginals, millinats."""
    return 1e3 * np.mean(0.5 * (np.log(p[2] / o[2]) + (o[2] + (o[1] - p[1]) ** 2) / p[2] - 1))


def check():
    for problem in ("1d", "2d"):
        a, n = train(problem, 0.1, 1e-6, "double", 1, check_at=50)
        print(problem, "analytic", a, "numerical", n)


def compare():
    print("Predictive KL from the double-precision run, millinats per test point.")
    print("N=50000, batch 1000, 1500 steps, M=60 (1d) or 100 (2d), one run per cell.")
    print("'fail': a factorisation failed or the parameters became non-finite.")
    print("The last columns are the double run's final minus true log lengthscale and log noise variance.")
    runs = [("double", 1), ("double", 2)] + [(c, 1) for c in CONFIGS if c != "double"]
    jobs = [(p, sd, j, c, s) for p in ("1d", "2d") for sd in NOISE for j in JITTER for c, s in runs]
    with Pool(6) as pool:
        R = dict(pool.imap_unordered(job, jobs))
    names = ["seed 2"] + [c for c, _ in runs[2:]]
    print("%2s %5s %6s " % ("", "sd", "jitter") + " ".join("%20s" % n for n in names) + "    d log l  d log noise")
    for p in ("1d", "2d"):
        for sd in NOISE:
            for j in JITTER:
                o = R[p, sd, j, "double", 1]
                x = [R[(p, sd, j) + k] for k in runs[1:]]
                t = o[0] - data(p, sd)[4]
                print("%2s %5.2f %6.0e " % (p, sd, j) + " ".join(
                    "%20s" % ("fail" if v is None else "%.1e" % kl(o, v)) for v in x)
                    + "   %8.2f %8.2f" % (t[1], t[2]))


if __name__ == "__main__":
    t0 = time.time()
    {"check": check, "train": compare}[sys.argv[1]]()
    print("# %.0f s" % (time.time() - t0), file=sys.stderr)
