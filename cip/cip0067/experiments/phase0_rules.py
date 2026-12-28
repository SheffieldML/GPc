"""CIP-0067 Phase 0: checks for the decision rules not covered by phase0_baseline.

--part bound: at the true parameters and the optimal q, how many nats of the
collapsed bound are lost to relative jitter and to the active-set tolerance.
--part train: N=50,000, sod1000 start, one dataset per noise level. CSvgp with Z
pivoted once and several natural-gradient step sizes; the prototype holding q(u)
and q(v); and Z pivoted at half the variogram lengthscale.
"""
import argparse
import time

from phase0_baseline import *  # noqa: F401,F403
from start_heuristics import variogram_start

N = 50000


def data(problem, sd, ds):
    dim, ltrue, l0, mz, mg = PROBLEMS[problem]

    def lattice(k):
        g = np.linspace(0, 1, k)
        return g[:, None] if dim == 1 else np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)

    Z, grid = lattice(mz), lattice(mg)
    rng = np.random.default_rng(ds)
    X, Xs = rng.random((N, dim)), rng.random((1000, dim))
    tt = np.array([0.0, np.log(ltrue), 2 * np.log(sd)])
    G = grid[greedy(grid, tt, 1e-10, 900)]
    Lg = chol(rbf(G, G, tt) + 1e-12 * np.eye(len(G)))
    w = tri(Lg, np.eye(len(G))).T @ rng.standard_normal(len(G))
    Y = np.concatenate([rbf(X[i:i + 5000], G, tt) @ w for i in range(0, N, 5000)])
    Y = Y + sd * rng.standard_normal(N)
    th0 = np.array([0.0, np.log(l0), 2 * np.log(sd) + np.log(3)])
    return X, Y, Xs, Z, grid, tt, th0, rng.permutation(N)


def bound(th, X, Y, Z, jitter):
    s2, v = np.exp(th[2]), np.exp(th[0])
    L = chol(rbf(Z, Z, th) + jitter * v * np.eye(len(Z)))
    G, b, q = np.eye(len(Z)), np.zeros(len(Z)), 0.0
    for i in range(0, N, 5000):
        A = tri(L, rbf(Z, X[i:i + 5000], th))
        G += A @ A.T / s2
        b += A @ Y[i:i + 5000] / s2
        q += (A * A).sum()
    LB = chol(G)
    c = tri(LB, b)
    return (-0.5 * N * np.log(2 * np.pi * s2) - np.log(np.diag(LB)).sum() - 0.5 * (Y @ Y) / s2
            + 0.5 * c @ c - 0.5 * (N * v - q) / s2)


def part_bound(problem):
    for sd in (0.01, 0.1, 1.0, 5.0):
        X, Y, Xs, Z, grid, tt, _, _ = data(problem, sd, 0)
        ref = bound(tt, X, Y, grid[greedy(grid, tt, 1e-11, 900)], 1e-13)
        out = []
        for j in (1e-4, 1e-5, 1e-6, 1e-8, 1e-10):
            try:
                out.append("jitter %.0e: %.3g" % (j, ref - bound(tt, X, Y, Z, j)))
            except np.linalg.LinAlgError:
                out.append("jitter %.0e: FAILED" % j)
        for tol in (1e-4, 1e-6, 1e-8, 1e-10):
            p = greedy(Z, tt, tol, len(Z))
            try:
                out.append("tol %.0e: %.3g (r=%d)" % (tol, ref - bound(tt, X, Y, Z[p], 0.0), len(p)))
            except np.linalg.LinAlgError:
                out.append("tol %.0e: FAILED" % tol)
        print("%s sd=%g loss in nats | %s" % (problem, sd, " | ".join(out)), flush=True)


def part_train(problem, binary, noise):
    steps = 3000
    for sd in noise:
        X, Y, Xs, Z, grid, tt, th0, perm = data(problem, sd, 0)
        oracle = reference(tt, X, Y, grid, Xs)[2]
        rows = []

        def add(name, th, pred, sec):
            rows.append((name, reference(th, X, Y, grid)[0], kl(oracle, pred), np.exp(th[1]), sec))

        start = sod(X[perm[:1000]], Y[perm[:1000]], th0)
        Zp = Z[greedy(Z, start, 1e-6, len(Z))]
        for batch in (100, 1000):
            for g, dec, nm in ((0.5, 1, "g0.5"), (0.1, 1, "g0.1"), (0.02, 1, "g0.02"),
                               (0.1, 0.1 ** (1 / steps), "g0.1-0.01")):
                r, note = csvgp(binary, X, Y, Zp, Xs, start, 1, 1, steps, batch, g, dec)
                if r is None:
                    rows.append(("B%d-%s" % (batch, nm), np.nan, np.nan, np.nan, 0))
                else:
                    add("B%d-%s" % (batch, nm), *r)
        vs = variogram_start(X, Y, np.random.default_rng(50))
        half = vs - np.array([0, np.log(2), 0])
        for nm, t in (("vario-piv", vs), ("vario-piv-half", half)):
            zz = Z[greedy(Z, t, 1e-6, len(Z))]
            r, note = csvgp(binary, X, Y, zz, Xs, vs, 1, 1, steps, 1000)
            if r is not None:
                add(nm + "(%d)" % len(zz), *r)
        for hold in ("u", "v"):
            t = time.time()
            try:
                ths, sizes, (r, m, S) = proto.train(X, Y, Z, start, hold, seed=1, B=1000,
                                                    steps=steps, return_state=True)
                L = chol(rbf(Z[r], Z[r], ths[-1]))
                A = tri(L, rbf(Z[r], Xs, ths[-1]))
                Sv = tri(L, tri(L, S).T)
                add("active-" + hold, ths[-1],
                    (A.T @ tri(L, m), np.exp(ths[-1][0]) - (A * A).sum(0)
                     + np.einsum("ib,ij,jb->b", A, Sv, A) + np.exp(ths[-1][2])), time.time() - t)
            except np.linalg.LinAlgError as ex:
                rows.append(("active-" + hold, np.nan, np.nan, np.nan, 0))
        top = max([reference(tt, X, Y, grid)[0], reference(start, X, Y, grid)[0]]
                  + [r[1] for r in rows if np.isfinite(r[1])])
        for name, f, k, ell, sec in rows:
            print("%s sd=%g ds0 %-20s gap %9.2f kl %9.3f l=%.3f sec %6.1f res 0" % (
                problem, sd, name, top - f, k, ell, sec), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", choices=PROBLEMS, required=True)
    ap.add_argument("--part", choices=["bound", "train"], required=True)
    ap.add_argument("--bin", default="")
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 1.0, 5.0], help="for --part train")
    a = ap.parse_args()
    part_bound(a.problem) if a.part == "bound" else part_train(a.problem, a.bin, a.noise)
