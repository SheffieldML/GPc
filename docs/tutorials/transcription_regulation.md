# Transcriptional regulation with nonlinear ODE likelihoods

**GPc path:** [CIP-0063](../../cip/cip0063.md) / [REQ-0027](../../requirements/req0027_nonlinear-latent-force-ode-likelihoods.md). A GP latent force on a dense time grid drives first-order gene ODEs; observations are noisy gene expression at a few times. Inference alternates control-variable updates of \(f\) with kinetic moves on \(\boldsymbol\psi\) (random-walk or HMC) at **fixed** kernel hyperparameters.

## Python

```python
import numpy as np
import gpc

# Observation times must lie on even nodes of an odd-length uniform grid.
P = 41
t_grid = np.linspace(0.0, 6.0, P)
t_obs = t_grid[::4]  # every other even index is fine if spacing keeps parity
Y = 0.4 + 0.2 * np.sin(2 * np.pi * t_obs / 6.0)
Y = Y[:, None]

m = gpc.models.TranscriptionRegulation(
    t_obs, Y, grid_points=P, responses="activation", link="exp"
)
m.set_kinetics(0, B=0.08, D=1.0, gamma=0.7, sigma=0.15)

# Alternating CV + RW (or kinetic="hmc")
res = gpc.inference.transcription_mcmc(
    m, num_samples=200, burn_in=100, thin=2, seed=1, kinetic="rw"
)
# res.f : (S, P) latent on the grid
# res.a : exp(f) under the exp link
# res.kinetics : constrained ψ draws with res.kinetic_names

# Fixed-ψ cross-check
ess = gpc.inference.elliptical_slice(m, num_samples=100, burn_in=50, seed=2)
```

Native twin: `examples/demo_p53.cpp` (synthetic course; build with `make demo_p53`).

## Data note (p53 / LexA)

Barenco et al. (2006) p53 and Rogers et al. (2007) LexA fixtures are **not** shipped until redistribution rights are confirmed. Prefer synthetic data in CI; a follow-on can fetch via pods ([CIP-0022](../../cip/cip0022.md)) for the published analysis (gate O7, informative).

## Capability

Nonlinear latent-force ODE likelihoods: C++ `CTranscriptionModel` / `CTranscriptionMcmc`, Python `gpc.models.TranscriptionRegulation` + `gpc.inference.transcription_mcmc`.
