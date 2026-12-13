#!/usr/bin/env python3
"""CIP-005C Wave 2: SVI Bayesian GPLVM teaching smoke.

Run from a GPyc install::

    python python/examples/svi_bayesian_gplvm.py
"""

from __future__ import annotations

import numpy as np

import gpc


def main() -> None:
    rng = np.random.default_rng(42)
    Y = rng.standard_normal((20, 3))
    m = gpc.SviBayesianGPLVM(Y, input_dim=2, num_inducing=5, beta=2.0)
    print(f"elbo before={m.elbo():.6g}")
    m.optimize(iters=10, batch_size=10, adam_lr=1e-2)
    print(f"elbo after={m.elbo():.6g}")
    print(f"latent_mean {m.latent_mean().shape}, inducing {m.inducing_inputs().shape}")


if __name__ == "__main__":
    main()
