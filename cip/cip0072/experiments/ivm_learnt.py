"""CIP-0072: gpc.IVM with learnt kernel parameters, by selection criterion.

Two inputs, N=2,000, errors against the true boundary. Give the seeds as arguments:
    python ivm_learnt.py 0 1 2 3
"""
import sys
import numpy as np
import gpc

for seed in map(int, sys.argv[1:]):
    for flip in (0.0, 0.1):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((2000, 2))
        truth = np.where(np.sin(2 * X[:, 0]) + X[:, 1] > 0, 1, -1)
        y = np.where(rng.random(2000) < flip, -truth, truth)
        for M in (25, 50, 100, 200):
            for crit in ("entropy", "random", "expected"):
                if crit == "entropy" and M == 200:
                    continue
                try:
                    m = gpc.IVM(X, y, num_active=M, select_crit=crit)
                    m.optimize(kern_iters=30, noise_iters=0)
                    p = m.predict_proba(X)[:, 0]
                    e = np.mean(np.where(p > 0.5, 1, -1) != truth)
                    nl = -np.log(np.where(y > 0, p, 1 - p).clip(1e-12)).mean()
                except Exception as ex:  # one entropy fit: matrix not positive definite
                    e = nl = np.nan
                    print(seed, M, crit, ex, file=sys.stderr)
                print(seed, flip, M, crit, f"{e:.4f} {nl:.4f}", flush=True)
