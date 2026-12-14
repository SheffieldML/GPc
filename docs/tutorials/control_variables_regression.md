# Control-variable MCMC at fixed hyperparameters (1-D regression)

**GPy counterpart:** no built-in control-variable sampler.  
**GPc path:** dense FTC regression (or classification), then control-variable Metropolis–Hastings of the training latents \(\mathbf f\) at the current \(\theta\) ([CIP-0062](../../cip/cip0062.md), [REQ-0020](../../requirements/req0020_posterior-samples-of-latent-functions.md)). Python: `gpc.inference.control_variables`. CLI: `gp cvar` on a learned dense FTC `.model` (same CSV layout as the Python helper / `gp ess`).

This sampler targets the same conditional as [elliptical slice sampling](./ess_probit.md): \(p(\mathbf f\mid\mathbf y,\theta)\). The move is different. Auxiliary values \(\mathbf f_c\) live at \(M\ll N\) control inputs \(\mathbf X_c\). Each sweep proposes one control site from its prior conditional, redraws \(\mathbf f\) from the conditional GP prior, and accepts with the likelihood ratio alone. Placement of \(\mathbf X_c\) affects mixing, never the stationary distribution.

On Gaussian regression the posterior is closed form, so sample means and variances can be checked against the exact posterior (the paper's 1-D KL setting). Against Laplace / EP, use the CIP-0058 harness column in `testEss` §7.

```python
import numpy as np
import gpc

rng = np.random.default_rng(0)
X = np.linspace(-1.0, 1.0, 12)[:, None]
f_true = np.sin(2.5 * X[:, 0])
Y = (f_true + 0.15 * rng.standard_normal(12))[:, None]

m = gpc.models.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
m.optimize(iters=40)

# Explicit control inputs (or omit control_inputs= to place / adapt).
Xc = np.linspace(-1.0, 1.0, 3)[:, None]
cvar = gpc.inference.control_variables(
    m, num_samples=500, burn_in=100, seed=1, control_inputs=Xc
)
print(cvar.samples.shape)                 # (500, 12)
print(cvar.control_inputs.shape)          # frozen Xc used for retained draws
print(cvar.accept_rate, cvar.residual_trace_fraction)
cvar.to_csv("control_var_latents.csv")

# Cross-check against ESS at the same theta.
ess = gpc.inference.elliptical_slice(m, num_samples=500, burn_in=100, seed=2)
print(np.max(np.abs(cvar.samples.mean(0) - ess.samples.mean(0))))
```

`control_inputs=None` runs prior-stage placement (and optional acceptance-stage growth during burn-in) via `trace_threshold`, `target_accept`, `num_control`, and `max_control`. After burn-in the factors stay frozen across `sample()` calls.

From a saved dense FTC model:

```bash
gp -s 1 cvar -n 400 -b 100 train.csv gp_model gp_cvar.csv
```

Sparse / SVGP / DeepGP models and multi-output (\(D>1\)) are refused in the first delivery. The joint \(p(\mathbf f,\theta\mid\mathbf y)\) path remains [whitened joint HMC](./whitened_joint_hmc.md).

See also [optimisers.md](../optimisers.md) and [ess_probit.md](./ess_probit.md).
