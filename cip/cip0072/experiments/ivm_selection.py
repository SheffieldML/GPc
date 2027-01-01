"""CIP-0072: selection rules for the IVM, in NumPy.

    python ivm_selection.py

A single-pass IVM (assumed density filtering, probit likelihood, RBF plus White kernel with
fixed parameters) that differs between rows only in how it chooses the next active point.
Errors are against the true boundary, averaged over random starts. If `gpc` is installed,
its IVM is run on the same data as a check; the two break ties differently.
"""
import numpy as np
from scipy.stats import norm

WHITE = np.exp(-2.0)  # gpc.IVM's default


def data(n, q, noise, seed):
    """Smooth boundary on up to five inputs; also returns the labels before flipping."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, q))
    w = np.random.default_rng(99).standard_normal((min(q, 5), 3))
    clean = np.where(np.sin(X[:, : w.shape[0]] @ w).sum(1) > 0, 1.0, -1.0)
    return X, np.where(r.random(n) < noise, -clean, clean), clean


def rbf(A, B, ell):
    d = (A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * A @ B.T
    return np.exp(-0.5 * np.maximum(d, 0) / ell**2)


def moments(y, mu, v, lapse=0.0):
    """g and nu as in CNoise::getNuG. `lapse` is a probability that the label is flipped."""
    s = np.sqrt(1.0 + v)
    z = y * mu / s
    if lapse:
        g = (1 - 2 * lapse) * norm.pdf(z) / (lapse + (1 - 2 * lapse) * norm.cdf(z)) * y / s
    else:
        g = np.exp(norm.logpdf(z) - norm.logcdf(z)) * y / s
    return g, g * g + g * mu / s**2


def gain(v, nu):
    return -0.5 * np.log(np.maximum(1 - v * nu, 1e-300))


def score(rule, r, y, mu, v, nu, lapse):
    if rule == "random":
        return r.random(len(y))
    if rule == "entropy":
        return gain(v, nu)
    if rule == "variance":
        return v.copy()
    p = lapse + (1 - 2 * lapse) * norm.cdf(mu / np.sqrt(1.0 + v))  # "expected"
    return sum(pr * gain(v, moments(np.full(len(y), lab), mu, v, lapse)[1])
               for lab, pr in ((1.0, p), (-1.0, 1 - p)))


def ivm(X, y, M, rule, seed, ell, lapse=0.0, white=WHITE):
    r, n = np.random.default_rng(seed), len(X)
    mu, v, free = np.zeros(n), np.full(n, 1.0 + white), np.ones(n, bool)
    R, act, beta, m = np.zeros((M, n)), [], [], []
    for t in range(M):
        g, nu = moments(y, mu, v, lapse)
        s = np.where(free, score(rule, r, y, mu, v, nu, lapse), -np.inf)
        if t == 0:  # every point ties: start at random
            s = r.random(n)
        i = int(s.argmax())
        ni = max(nu[i], 1e-6)
        beta.append(ni / (1 - ni * v[i]))
        m.append(mu[i] + g[i] / ni)
        col = rbf(X, X[i : i + 1], ell)[:, 0]
        col[i] += white
        col -= R[:t].T @ R[:t, i]
        mu, v = mu + g[i] * col, v - ni * col**2
        R[t] = np.sqrt(ni) * col
        act.append(i)
        free[i] = False
    K = rbf(X[act], X[act], ell) + np.diag(white + 1 / np.array(beta))
    return act, np.linalg.solve(K, m)


RULES = (("entropy", {}), ("random", {}), ("variance", {}), ("expected", {}),
         ("entropy", dict(lapse=0.1)), ("expected", dict(lapse=0.1)), ("entropy", dict(white=1.0)))


def main():
    try:
        import gpc
    except ImportError:
        gpc = None
    for q, ell in ((2, 1.0), (10, 2.2)):
        Xt, _, yt = data(3000, q, 0.0, 1000)
        for noise in (0.0, 0.1, 0.2):
            for M in (50, 200):
                print(f"\nq={q} N=2000 M={M}, {noise:.0%} of labels flipped")
                if gpc and ell == 1.0:
                    X, y, _ = data(2000, q, noise, 0)
                    e = gpc.IVM(X, y, num_active=M)
                    e.select_points()
                    p = e.predict_proba(Xt)[:, 0]
                    print(f"  gpc.IVM entropy (one data set)  error {np.mean(np.where(p > 0.5, 1, -1) != yt):.3f}")
                for rule, kw in RULES:
                    err, bad = [], []
                    for seed in range(5):
                        X, y, clean = data(2000, q, noise, seed)
                        act, al = ivm(X, y, M, rule, seed, ell, **kw)
                        err.append(np.mean(np.where(rbf(Xt, X[act], ell) @ al > 0, 1, -1) != yt))
                        bad.append(np.mean(y[act] != clean[act]))
                    name = rule + "".join(f" {a}={b:g}" for a, b in kw.items())
                    print(f"  {name:20s} error {np.mean(err):.3f} (range {min(err):.3f} to {max(err):.3f})"
                          f"  mislabelled in active set {np.mean(bad):.0%}", flush=True)


if __name__ == "__main__":
    main()
