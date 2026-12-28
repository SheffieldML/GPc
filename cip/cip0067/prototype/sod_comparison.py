"""CIP-0067: subset of data (SoD) as a baseline and as a starting point.

Uses the 18 datasets of active_set_svgp.py. Arms:

  exact       exact GP on all data, parameters by L-BFGS from the true values
  sod<n>      exact GP on n random points, L-BFGS from the poor starting value;
              predictions use those n points only
  sod<n>+all  parameters from sod<n>, exact GP predictions from all the data
              (separates parameter error from lost data)
  svgp-<c>    active-set SVGP from the poor start, coordinates c in u, v, alt
  sod300>svgp-<c>  the same, started at the sod300 parameters

gap: exact log marginal likelihood at its optimum minus that at the learned
parameters (nats). --kuu jitter replaces the active set with all 60 points and a
fixed relative jitter of 1e-6; --gamma sets the natural-gradient step. kl: mean over 500 test points of KL(oracle || model) for the
predictive density of y, in millinats, where the oracle is the exact GP on all
data at the true parameters. sec: training time on one thread; SVGP times
include finite-difference gradients and so overstate the cost of the method.
"""
import argparse
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import minimize

from active_set_svgp import chol, kzz, lml, rbf, train, tri


def nlml_grad(th, X, Y):
    K = rbf(X, X, th)
    try:
        L = chol(K + np.exp(th[2]) * np.eye(len(X)))
    except np.linalg.LinAlgError:
        return 1e10, np.zeros(3)
    Ki = cho_solve((L, True), np.eye(len(X)))
    a = Ki @ Y
    W = np.outer(a, a) - Ki
    D2 = (X[:, None] - X[None]) ** 2 * np.exp(-2 * th[1])
    g = 0.5 * np.array([(W * K).sum(), (W * K * D2).sum(), np.exp(th[2]) * np.trace(W)])
    f = 0.5 * Y @ a + np.log(np.diag(L)).sum() + 0.5 * len(X) * np.log(2 * np.pi)
    return f, -g


def fit(X, Y, th0):
    return minimize(nlml_grad, th0, args=(X, Y), jac=True, method="L-BFGS-B",
                    bounds=[(-12, 12)] * 3, options=dict(maxiter=200)).x


def predict_exact(th, X, Y, Xs):
    L = chol(rbf(X, X, th) + np.exp(th[2]) * np.eye(len(X)))
    A = tri(L, rbf(X, Xs, th))
    return A.T @ tri(L, Y), np.exp(th[0]) - (A * A).sum(0) + np.exp(th[2])


def predict_svgp(th, Zr, m, S, Xs, jitter=0.0):
    L = chol(kzz(Zr, th, jitter))
    A = tri(L, rbf(Zr, Xs, th))
    Sv = tri(L, tri(L, S).T)
    var = np.exp(th[0]) - (A * A).sum(0) + np.einsum("ib,ij,jb->b", A, Sv, A)
    return A.T @ tri(L, m), var + np.exp(th[2])


def kl(o, p):
    return 1e3 * np.mean(0.5 * (np.log(p[1] / o[1]) + (o[1] + (o[0] - p[0]) ** 2) / p[1] - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["grow", "shrink"], required=True)
    ap.add_argument("--noise", type=float, nargs="+", default=[0.1, 1.0, 5.0])
    ap.add_argument("--kuu", choices=["pivoted", "jitter"], default="pivoted")
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--starts", nargs="+", default=["svgp", "sod300>svgp"])
    ap.add_argument("--coords", nargs="+", default=["u", "v", "alt"])
    a = ap.parse_args()
    jitter = 1e-6 if a.kuu == "jitter" else 0.0
    ltrue, l0 = {"grow": (0.3, 0.03), "shrink": (0.05, 1.0)}[a.case]
    N, Z = 1500, np.linspace(0, 1, 60)
    Xs = np.linspace(0.001, 0.999, 500)
    for sd in a.noise:
        for ds in range(3):
            rng = np.random.default_rng(ds)
            X = np.sort(rng.random(N))
            tt = np.array([0.0, np.log(ltrue), 2 * np.log(sd)])
            Y = (chol(rbf(X, X, tt) + 1e-9 * np.eye(N)) @ rng.standard_normal(N)
                 + sd * rng.standard_normal(N))
            th0 = [0.0, np.log(l0), 2 * np.log(sd) + np.log(3)]
            oracle = predict_exact(tt, X, Y, Xs)
            best = fit(X, Y, tt)
            top = lml(best, X, Y)

            def show(name, th, pred, sec):
                print("%s sd=%g ds%d %-16s gap %8.2f  kl %9.3f  l=%.3f  sec %.2f" % (
                    a.case, sd, ds, name, top - lml(th, X, Y), kl(oracle, pred),
                    np.exp(th[1]), sec), flush=True)

            show("exact", best, predict_exact(best, X, Y, Xs), 0)
            srng = np.random.default_rng(100 + ds)
            perm = srng.permutation(N)
            start = None
            for n in (150, 300, 600):
                i = perm[:n]
                t = time.time()
                th = fit(X[i], Y[i], th0)
                t = time.time() - t
                show("sod%d" % n, th, predict_exact(th, X[i], Y[i], Xs), t)
                show("sod%d+all" % n, th, predict_exact(th, X, Y, Xs), t)
                if n == 300:
                    start, tstart = th, t
            for label, s, extra in (("svgp", th0, 0.0), ("sod300>svgp", start, tstart)):
                if label not in a.starts:
                    continue
                for c in a.coords:
                    t = time.time()
                    try:
                        ths, _, (r, m, S) = train(X, Y, Z, s, c, seed=ds + 1, return_state=True,
                                                  gamma=a.gamma, jitter=jitter)
                        show(label + "-" + c, ths[-1], predict_svgp(ths[-1], Z[r], m, S, Xs, jitter),
                             time.time() - t + extra)
                    except np.linalg.LinAlgError as ex:
                        print("%s sd=%g ds%d %s-%s FAILED %s" % (a.case, sd, ds, label, c, ex), flush=True)


if __name__ == "__main__":
    main()
