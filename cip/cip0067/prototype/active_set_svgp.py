"""Prototype for CIP-0067: SVGP with a pivoted active inducing set.

1-D RBF regression, Gaussian likelihood, fixed Z. Compares which coordinates of
q are held fixed in the kernel-parameter step: "u", "v" (whitened) or "alt".

State is (r, m, S) for the active inducing variables only. Kernel-parameter
gradients are central differences, with the active set held fixed.

    python active_set_svgp.py --case grow
    python active_set_svgp.py --case shrink

Each row prints gap = exact GP log marginal likelihood at its optimum minus the
exact log marginal likelihood at the learned parameters, after 300 / 1000 / 3000
steps (nats, lower is better).
"""
import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.linalg import cholesky, qr, solve_triangular
from scipy.optimize import minimize

# theta = (log signal variance, log lengthscale, log noise variance)


def tri(L, B):
    return solve_triangular(L, B, lower=True, check_finite=False)


def rbf(A, B, th):
    return np.exp(th[0] - 0.5 * (A[:, None] - B[None]) ** 2 * np.exp(-2 * th[1]))


def kzz(Z, th, jitter=0.0):
    """K_uu, with jitter relative to the signal variance."""
    return rbf(Z, Z, th) + jitter * np.exp(th[0]) * np.eye(len(Z))


def sym(S):
    return 0.5 * (S + S.T)


def chol(K):
    return cholesky(K, lower=True)


def pivots(K, tol):
    """Pivot order of a Cholesky stopped when max residual <= tol * max diag."""
    M = len(K)
    d = np.diag(K).copy()
    stop = tol * d.max()
    V = np.zeros((M, M))
    p = []
    for m in range(M):
        i = int(np.argmax(d))
        if d[i] <= stop:
            break
        V[m] = (K[i] - V[:m, i] @ V[:m]) / np.sqrt(d[i])
        d = d - V[m] ** 2
        d[i] = -1.0
        p.append(i)
    return np.array(p)


def transfer(K, r, m, S, rnew):
    """Move q(u_r) to q(u_rnew) through the prior conditional."""
    L = chol(K[np.ix_(r, r)])
    P = solve_triangular(L.T, tri(L, K[np.ix_(r, rnew)]), lower=False).T
    # Points already active keep their exact values.
    pos = {a: i for i, a in enumerate(r)}
    for i, a in enumerate(rnew):
        if a in pos:
            P[i] = 0.0
            P[i, pos[a]] = 1.0
    C = K[np.ix_(rnew, rnew)] - P @ K[np.ix_(r, rnew)]
    kept = np.array([a in pos for a in rnew])
    C[kept] = 0.0
    C[:, kept] = 0.0
    return P @ m, sym(C + P @ S @ P.T)


def elbo_whitened(th, Zr, mv, Sv, x, y, c, jitter=0.0):
    L = chol(kzz(Zr, th, jitter))
    A = tri(L, rbf(Zr, x, th))
    s2 = np.exp(th[2])
    mu = A.T @ mv
    var = np.exp(th[0]) - (A * A).sum(0) + np.einsum("ib,ij,jb->b", A, Sv, A)
    data = c * (-0.5 * np.log(2 * np.pi * s2) - ((y - mu) ** 2 + var) / (2 * s2)).sum()
    kl = 0.5 * (np.trace(Sv) + mv @ mv - len(mv) - np.linalg.slogdet(Sv)[1])
    return data - kl


def elbo_u(th, Zr, mu_r, S_rr, x, y, c, jitter=0.0):
    L = chol(kzz(Zr, th, jitter))
    return elbo_whitened(th, Zr, tri(L, mu_r), sym(tri(L, tri(L, S_rr).T)), x, y, c, jitter)


def lq_natgrad(mv, Sv, A, y, beta, c, gamma):
    """Natural-gradient step in whitened coordinates; precision factor by LQ."""
    r = len(mv)
    Rinv = np.linalg.inv(chol(Sv)).T
    W = np.hstack([np.sqrt(1 - gamma) * Rinv, np.sqrt(gamma) * np.eye(r),
                   np.sqrt(gamma * c * beta) * A])
    T = qr(W.T, mode="r", check_finite=False)[0][:r]
    h = (1 - gamma) * Rinv @ (Rinv.T @ mv) + gamma * c * beta * A @ y
    Tinv = np.linalg.inv(T)
    S = Tinv @ Tinv.T
    return S @ h, S


def lml(th, X, Y):
    L = chol(rbf(X, X, th) + np.exp(th[2]) * np.eye(len(X)))
    a = tri(L, Y)
    return -0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * len(X) * np.log(2 * np.pi)


def train(X, Y, Z, th0, hold, tol=1e-6, steps=3000, B=100, gamma=0.1, lr=0.02,
          seed=1, checkpoints=(300, 1000), return_state=False, jitter=0.0):
    """jitter > 0 uses every point with K_uu + jitter * variance * I, not an active set."""
    select = (lambda K: np.arange(len(K))) if jitter else (lambda K: pivots(K, tol))
    rng = np.random.default_rng(seed)
    th = np.array(th0, float)
    N = len(X)
    c = N / B
    K = kzz(Z, th, jitter)
    r = select(K)
    m = np.zeros(len(r))
    S = K[np.ix_(r, r)]
    a1, a2 = np.zeros(3), np.zeros(3)
    saved, sizes = [], []
    for it in range(steps):
        if it in checkpoints:
            saved.append(th.copy())
        coord = hold if hold != "alt" else "uv"[it % 2]
        K = kzz(Z, th, jitter)
        rnew = select(K)
        if not np.array_equal(rnew, r):
            m, S = transfer(K, r, m, S, rnew)
            r = rnew
        sizes.append(len(r))
        Zr = Z[r]
        L = chol(K[np.ix_(r, r)])
        mv, Sv = tri(L, m), sym(tri(L, tri(L, S).T))

        b = rng.choice(N, B, False)
        A = tri(L, rbf(Zr, X[b], th))
        mv, Sv = lq_natgrad(mv, Sv, A, Y[b], np.exp(-th[2]), c, gamma)
        m, S = L @ mv, sym(L @ Sv @ L.T)

        b = rng.choice(N, B, False)  # fresh batch for the kernel parameters
        if coord == "v":
            f = lambda q: elbo_whitened(q, Zr, mv, Sv, X[b], Y[b], c, jitter)
        else:
            f = lambda q: elbo_u(q, Zr, m, S, X[b], Y[b], c, jitter)
        g = np.array([(f(th + e) - f(th - e)) / 2e-4 for e in 1e-4 * np.eye(3)]) / N
        a1 = 0.9 * a1 + 0.1 * g
        a2 = 0.999 * a2 + 0.001 * g * g
        th = th + lr * (1 - 0.9 * it / steps) * (a1 / (1 - 0.9 ** (it + 1))) / (
            np.sqrt(a2 / (1 - 0.999 ** (it + 1))) + 1e-8)
        if coord == "v":
            L = chol(kzz(Zr, th, jitter))
            m, S = L @ mv, sym(L @ Sv @ L.T)
    if return_state:
        return saved + [th], sizes, (r, m, S)
    return saved + [th], sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["grow", "shrink"], required=True)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 1.0, 5.0])
    ap.add_argument("--datasets", type=int, default=3)
    ap.add_argument("--hold", nargs="+", default=["u", "v", "alt"])
    ap.add_argument("--gamma", type=float, default=0.1)
    a = ap.parse_args()
    ltrue, l0 = {"grow": (0.3, 0.03), "shrink": (0.05, 1.0)}[a.case]
    N, M = 1500, 60
    for sd in a.noise:
        for ds in range(a.datasets):
            rng = np.random.default_rng(ds)
            X = np.sort(rng.random(N))
            tt = [0.0, np.log(ltrue), 2 * np.log(sd)]
            Lt = chol(rbf(X, X, tt) + 1e-9 * np.eye(N))
            Y = Lt @ rng.standard_normal(N) + sd * rng.standard_normal(N)
            o = minimize(lambda q: -lml(q, X, Y), tt, method="L-BFGS-B", options=dict(maxiter=40))
            th0 = [0.0, np.log(l0), 2 * np.log(sd) + np.log(3)]
            for hold in a.hold:
                try:
                    ths, sizes = train(X, Y, np.linspace(0, 1, M), th0, hold, seed=ds + 1, gamma=a.gamma)
                    gaps = "/".join("%.1f" % (-o.fun - lml(q, X, Y)) for q in ths)
                    print("%s sd=%g ds%d hold=%-3s gap %s  l=%.3f (ML %.3f)  r %d->%d" % (
                        a.case, sd, ds, hold, gaps, np.exp(ths[-1][1]), np.exp(o.x[1]),
                        sizes[0], sizes[-1]), flush=True)
                except np.linalg.LinAlgError as ex:
                    print("%s sd=%g ds%d hold=%s FAILED %s" % (a.case, sd, ds, hold, ex), flush=True)


if __name__ == "__main__":
    main()
