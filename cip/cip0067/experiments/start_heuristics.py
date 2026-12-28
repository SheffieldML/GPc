"""CIP-0067: cheap starting lengthscales from inter-point distances.

Same data as phase0_baseline.py. median: lengthscale = median pairwise distance,
signal and noise variance each half of var(y). variogram: least-squares fit of
s2 + v (1 - exp(-h^2 / 2 l^2)) to binned squared differences of y over 2e6
random pairs. "+pass" is the collapsed optimal q on all data at fixed
parameters; "+sod" is L-BFGS on 1000 random points; "+csvgp" is the unmodified
CSvgp with Z pivoted once at the start and batches of 1000.
"""
import argparse
import time

from phase0_baseline import *  # noqa: F401,F403 (sets thread count first)
from scipy.optimize import least_squares


def median_start(X, Y, rng):
    i, j = rng.integers(len(X), size=(2, 20000))
    d = np.sqrt(((X[i] - X[j]) ** 2).sum(1))
    v = np.log(Y.var() / 2)
    return np.array([v, np.log(np.median(d)), v])


def variogram_start(X, Y, rng, pairs=2000000, bins=60):
    i, j = rng.integers(len(X), size=(2, pairs))
    keep = i != j
    h = np.sqrt(((X[i] - X[j]) ** 2).sum(1))[keep]
    g = 0.5 * ((Y[i] - Y[j]) ** 2)[keep]
    edges = np.quantile(h, np.linspace(0, 0.8, bins + 1))
    edges = np.unique(np.concatenate([edges[0] + (edges[1] - edges[0]) * np.linspace(0, 1, 9), edges[1:]]))
    b = np.digitize(h, edges)
    ok = [k for k in range(1, len(edges)) if (b == k).sum() > 30]
    H = np.array([h[b == k].mean() for k in ok])
    G = np.array([g[b == k].mean() for k in ok])
    n = np.array([(b == k).sum() for k in ok])

    def resid(t):
        m = np.exp(t[2]) + np.exp(t[0]) * -np.expm1(-0.5 * H ** 2 * np.exp(-2 * t[1]))
        return np.sqrt(n) * (G - m) / m

    v = Y.var()
    lo, hi = np.log(H[0]), np.log(H[-1])
    fits = [least_squares(resid, [np.log(v / 2), l, np.log(v / 2)],
                          bounds=([-12, lo, -12], [12, hi + 2, 12])) for l in np.linspace(lo, hi, 6)]
    return min(fits, key=lambda f: f.cost).x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", choices=PROBLEMS, required=True)
    ap.add_argument("--bin", required=True)
    a = ap.parse_args()
    dim, ltrue, l0, mz, mg = PROBLEMS[a.problem]
    N = 50000

    def lattice(k):
        g = np.linspace(0, 1, k)
        return g[:, None] if dim == 1 else np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)

    Z, grid = lattice(mz), lattice(mg)
    for sd in (0.1, 1.0, 5.0):
        for ds in range(2):
            rng = np.random.default_rng(ds)
            X = rng.random((N, dim))
            Xs = rng.random((1000, dim))
            tt = np.array([0.0, np.log(ltrue), 2 * np.log(sd)])
            G = grid[greedy(grid, tt, 1e-10, 900)]
            Lg = chol(rbf(G, G, tt) + 1e-12 * np.eye(len(G)))
            w = tri(Lg, np.eye(len(G))).T @ rng.standard_normal(len(G))
            Y = np.concatenate([rbf(X[i:i + 5000], G, tt) @ w for i in range(0, N, 5000)])
            Y = Y + sd * rng.standard_normal(N)
            perm = rng.permutation(N)[:1000]
            oracle = reference(tt, X, Y, grid, Xs)[2]
            rows = []

            def full(name, th, sec):
                t = time.time()
                _, _, p = collapsed(th, X, Y, Z[greedy(Z, th, 1e-6, len(Z))], Xs)
                sec += time.time() - t
                rows.append((name, reference(th, X, Y, grid)[0], kl(oracle, p), np.exp(th[1]), sec))

            for name, fn in (("median", median_start), ("variogram", variogram_start)):
                t = time.time()
                th = fn(X, Y, np.random.default_rng(50 + ds))
                t = time.time() - t
                full(name + "+pass", th, t)
                t1 = time.time()
                full(name + "+sod+pass", sod(X[perm], Y[perm], th), 0)
                rows[-1] = rows[-1][:4] + (t + time.time() - t1,)
                Zp = Z[greedy(Z, th, 1e-6, len(Z))]
                r, note = csvgp(a.bin, X, Y, Zp, Xs, th, 1, ds + 1, 3000, 1000)
                if r is None:
                    rows.append((name + "+csvgp", np.nan, np.nan, np.nan, 0))
                else:
                    rows.append((name + "+csvgp", reference(r[0], X, Y, grid)[0], kl(oracle, r[1]),
                                 np.exp(r[0][1]), t + r[2]))
            top = max([reference(tt, X, Y, grid)[0]] + [r[1] for r in rows if np.isfinite(r[1])])
            for name, f, k, ell, sec in rows:
                print("%s sd=%g ds%d %-18s gap %9.2f kl %9.3f l=%.3f sec %6.1f res 0" % (
                    a.problem, sd, ds, name, top - f, k, ell, sec), flush=True)


if __name__ == "__main__":
    main()
