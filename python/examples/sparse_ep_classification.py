#!/usr/bin/env python3
"""CIP-005D: sparse EP / EPDTC classification via gpc (GPy 1.16 parity teaching).

Run from a GPyc install::

    python python/examples/sparse_ep_classification.py
"""

from __future__ import annotations

import numpy as np

import gpc


def main() -> None:
    rng = np.random.default_rng(0)
    n, m = 40, 8
    X = rng.normal(size=(n, 2))
    Y = (X[:, :1].sum(axis=1, keepdims=True) > 0).astype(float)
    Z = X[:: n // m][:m].copy()

    k = gpc.kern.RBF(2)
    m_ep = gpc.models.SparseGPClassification(
        X, Y, Z=Z, kernel=k, inference="ep"
    )
    # Smoke: evaluate EP objective and predictive probs (full SCG may need
    # careful init on tiny toys; see python/tests/test_cip005D_epdtc.py).
    obj = m_ep.objective()
    prob, var = m_ep.predict(X[:5])
    print(f"SparseGPClassification EP objective={obj:.6g}")
    print(f"predict prob shape={np.asarray(prob).shape} var shape={np.asarray(var).shape}")


if __name__ == "__main__":
    main()
