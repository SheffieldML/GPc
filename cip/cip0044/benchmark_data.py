"""Shared benchmark data for CIP-0044 (GPc CInlaHyperparameters vs GPy CIP-0015).

Same generator as GPy's cip/cip0015/check_inla_prototype.py (numpy default_rng(1), 25 Bernoulli
points, logistic link on 3 sin(1.5 x)). Written once to benchmark_data.txt so that both
implementations read identical numbers rather than relying on matching RNG streams.
"""
import os
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(1)
X = np.sort(rng.uniform(-3, 3, (25, 1)), axis=0)
Y = (rng.uniform(size=(25, 1)) < 1 / (1 + np.exp(-3 * np.sin(1.5 * X)))).astype(float)
np.savetxt(os.path.join(here, "benchmark_data.txt"), np.hstack([X, Y]), fmt="%.17g")
print("wrote benchmark_data.txt:", X.shape[0], "points,", int(Y.sum()), "ones")
