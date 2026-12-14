# Latent samples at fixed hyperparameters (probit)

**GPy counterpart:** no built-in elliptical slice sampler. Stan samples a whitened joint `(eta, theta)` with NUTS; that answers a different question.  
**GPc path:** dense FTC classification, then elliptical slice sampling of the training latents `f` at the current `theta` ([CIP-0053](../../cip/cip0053.md), [REQ-0020](../../requirements/req0020_posterior-samples-of-latent-functions.md)). CLI: `gp ess` on a learned dense FTC `.model` (same CSV layout as the Python helper).

Laplace and EP approximate `p(f | y, theta)`. ESS draws from that same conditional. It does not move the hyperparameters, and it is not a joint posterior `p(f, theta | y)`. For the joint, use [whitened joint HMC](./whitened_joint_hmc.md) ([CIP-0057](../../cip/cip0057.md)). Sparse / SVGP / DeepGP models are outside this interface.

```python
import numpy as np
import gpc

X = np.linspace(0.0, 1.0, 12)[:, None]
Y = (X[:, 0] > 0.5).astype(float)[:, None]
m = gpc.models.GPClassification(X, Y, kernel=gpc.kern.RBF(1), inference="laplace")
m.optimize(iters=30)

ess = gpc.inference.elliptical_slice(m, num_samples=400, burn_in=100, seed=1)
print(ess.samples.shape)          # (400, 12) training latents
print(ess.log_likelihood.shape)   # site log p(y|f), not the marginal likelihood
ess.to_csv("probit_latents.csv")
```

From a saved dense FTC model (Gaussian `gp learn` works for a smoke path; classification models come from the Python / C++ API):

```bash
gp -s 1 ess -n 400 -b 100 train.csv gp_model gp_ess.csv
```

`f[i]` is the latent at training row `i`. The chain starts at the Laplace mode when Laplace inference is on, otherwise at the prior mean (zeros if there is no mean function). `burn_in` draws are discarded. `thin` keeps every thin-th state after that.

The same call works with `inference="ep"`. Hyperparameters stay at whatever `optimize` (or `set_by_path`) left them: post-hoc ESS given an HMC draw of `theta` is still a conditional sample, not a joint one.

`testEss` §7 is a table-driven harness ([CIP-0058](../../cip/cip0058.md)): easy probit / Poisson / Student-t rows plus hard-regime designs (separable probit, low-count Poisson, outliers, skew-Gaussian). Easy rows use absolute MAE bands; hard rows use SD-scaled mean and relative variance gates. Laplace and EP columns run where cavity moments exist ([CIP-0059](../../cip/cip0059.md)). Easy rows also run a [control-variable](./control_variables_regression.md) MCMC column ([CIP-0062](../../cip/cip0062.md)) against Laplace/EP and against ESS. Tolerances are Monte Carlo error plus the approximation gap, not a bitwise match.

See also [optimisers.md](../optimisers.md) (HMC over `theta` is the other sampler) and [hmc_sinc.md](./hmc_sinc.md).
