"""CIP-0067: does unwhitened q(u) need the active set to give a valid bound?

The CIP-002A singular case: 20 grid points on [-2, 2], Z = X, RBF plus bias,
lengthscale 0.8, beta 10. For 200 random targets, set q(u) to its optimum at
lengthscale 0.8, hold it fixed, and evaluate the ELBO at nearby lengthscales.
Prints the largest ELBO minus exact log marginal; a valid bound is never above 0.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from active_set_svgp import pivots

N, BETA = 20, 10.0
X = np.linspace(-2, 2, N)


def kern(ell):
    return 1.5 * np.exp(-0.5 * ((X[:, None] - X[None]) / ell) ** 2) + 0.2


def tri(L, B):
    return solve_triangular(L, B, lower=True)


def exact(K, y):
    L = cholesky(K + np.eye(N) / BETA, lower=True)
    a = tri(L, y)
    return -0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * N * np.log(2 * np.pi)


def data_term(mu, var, y):
    return (0.5 * np.log(BETA / (2 * np.pi)) - 0.5 * BETA * ((y - mu) ** 2 + var)).sum()


def optimum(K, r, jitter, y):
    L = cholesky(K[np.ix_(r, r)] + jitter * np.eye(len(r)), lower=True)
    A = tri(L, K[r])
    S = np.linalg.inv(np.eye(len(r)) + BETA * A @ A.T)
    return L @ (S @ (BETA * A @ y)), L @ S @ L.T


def elbo_triangular(K, r, jitter, m, S, y):
    L = cholesky(K[np.ix_(r, r)] + jitter * np.eye(len(r)), lower=True)
    A, mv = tri(L, K[r]), tri(L, m)
    Sv = tri(L, tri(L, S).T)
    var = np.diag(K) - (A * A).sum(0) + np.einsum("ib,ij,jb->b", A, Sv, A)
    kl = 0.5 * (np.trace(Sv) + mv @ mv - len(r) - np.linalg.slogdet(Sv)[1])
    return data_term(A.T @ mv, var, y) - kl


def elbo_inverse(K, r, jitter, m, S, y):
    Kuu = K[np.ix_(r, r)] + jitter * np.eye(len(r))
    Ki = np.linalg.inv(Kuu)
    P = K[:, r] @ Ki
    var = np.diag(K) - np.einsum("ij,ji->i", P, K[r]) + np.einsum("ij,jk,ik->i", P, S, P)
    kl = 0.5 * (np.trace(Ki @ S) + m @ Ki @ m - len(r)
                + np.linalg.slogdet(Kuu)[1] - np.linalg.slogdet(S)[1])
    return data_term(P @ m, var, y) - kl


def main():
    K0 = kern(0.8)
    full = np.arange(N)
    arms = [("explicit inverses, no jitter", elbo_inverse, full, 0.0),
            ("triangular solves, no jitter", elbo_triangular, full, 0.0),
            ("explicit inverses, jitter 1e-6", elbo_inverse, full, 1.7e-6),
            ("triangular solves, jitter 1e-6", elbo_triangular, full, 1.7e-6),
            ("triangular solves, active set 1e-6", elbo_triangular, pivots(K0, 1e-6), 0.0)]
    for name, f, r, jitter in arms:
        out = []
        for ell in (0.8, 0.79, 0.81, 0.7, 0.9):
            rng = np.random.default_rng(7)
            K, d, bad = kern(ell), [], 0
            for _ in range(200):
                y = np.sin(2 * X) + 0.3 * rng.standard_normal(N)
                try:
                    v = f(K, r, jitter, *optimum(K0, r, jitter, y), y) - exact(K, y)
                    if np.isfinite(v):
                        d.append(v)
                    else:
                        bad += 1
                except np.linalg.LinAlgError:
                    bad += 1
            out.append("l=%.2f %s%s" % (ell, "%.3g" % max(d) if d else "-", " (%d failed)" % bad if bad else ""))
        print("%-36s r=%2d  %s" % (name, len(r), "  ".join(out)))


if __name__ == "__main__":
    main()
