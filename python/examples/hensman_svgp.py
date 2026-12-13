#!/usr/bin/env python3
"""CIP-005C Wave 2: Hensman uncollapsed SVGP teaching smoke.

Run from a GPyc install::

    python python/examples/hensman_svgp.py

Collapsed DTCVAR sparse regression remains ``SparseGPRegression`` /
``examples/sparse_gp_regression_1d.ipynb``.
"""

from __future__ import annotations

import numpy as np

import gpc


def main() -> None:
    X = np.linspace(0, 2, 40)[:, None]
    Y = np.sin(X) + 0.05 * np.random.default_rng(0).normal(size=X.shape)
    Z = X[::5].copy()
    m = gpc.SVGP(X, Y, Z, kernel="rbf", beta=25.0)
    assert isinstance(m, gpc.models.CSvgp)
    print(f"elbo before={m.elbo():.6g}")
    m.optimize(iters=20, batch_size=X.shape[0], adam_lr=0.05, natgrad_gamma=0.5, seed=7)
    print(f"elbo after={m.elbo():.6g}")
    mu, var = m.predict(X[:5])
    print(f"predict mean shape={np.asarray(mu).shape} var shape={np.asarray(var).shape}")


if __name__ == "__main__":
    main()
