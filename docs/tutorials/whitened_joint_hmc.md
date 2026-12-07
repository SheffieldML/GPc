# Whitened joint HMC of latents and hyperparameters

**GPy counterpart:** none (Stan Users Guide whitened GP recipe; GPy HMC is hyperparameters only)

At fixed `theta`, [elliptical slice sampling](./ess_probit.md) draws from `p(f | y, theta)`. Hyperparameter [HMC](./hmc_sinc.md) draws from an approximate or marginal `p(theta | y)`. Whitened joint HMC ([CIP-0057](../../cip/cip0057.md)) targets the joint `p(eta, theta | y)` with

```text
f = mu(X) + U(theta)^T eta,    K(theta) = U^T U
```

so moving `theta` at fixed `eta` automatically moves `f`. That is the Stan-style path; it is not naive ESS then `theta | f`.

```python
import numpy as np
import gpc

X = np.linspace(0, 1, 20)[:, None]
Y = (np.sin(6 * X) > 0).astype(float)
m = gpc.models.GPClassification(X, Y, kernel=gpc.kern.RBF(1), inference="laplace")
gpc.inference.set_prior(m, "rbf.lengthscale", "gamma", 2.0, 1.0)
gpc.inference.set_prior(m, "rbf.variance", "gamma", 2.0, 1.0)
m.optimize()

joint = gpc.inference.whitened_joint_hmc(m, num_samples=400, burn_in=150, seed=1)
joint.to_csv("joint_samples.csv")
# Conditional gold standard at the same MAP theta:
ess = gpc.inference.elliptical_slice(m, num_samples=400, burn_in=100, seed=2)
```

Sparse approximations, SVGP, and DeepGP are refused. First delivery is fixed path-length HMC (dual averaging over burn-in only); full NUTS is deferred.

See also [optimisers.md](../optimisers.md) and [ess_probit.md](./ess_probit.md).
