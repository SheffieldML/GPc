#!/usr/bin/env python3
"""CIP-005E: IVM façade smoke (pairs with docs/tutorials/ivm_unitsquare.md).

Run from a GPyc install::

    python python/examples/ivm_unitsquare.py
"""

from __future__ import annotations

import numpy as np

import gpc


def main() -> None:
    rng = np.random.default_rng(1)
    n, d_active = 60, 12
    X = rng.uniform(-1.0, 1.0, size=(n, 2))
    Y = (X[:, :1] * X[:, 1:2] > 0).astype(float)

    model = gpc.IVM(X, Y, kernel="rbf", num_active=d_active)
    model.select_points()
    model.optimize(kern_iters=10, noise_iters=10)
    prob = model.predict_proba(X[:8])
    print(f"IVM num_active={model.num_active} predict_proba shape={np.asarray(prob).shape}")


if __name__ == "__main__":
    main()
