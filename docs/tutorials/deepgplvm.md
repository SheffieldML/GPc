# Collapsed deep GP-LVM

**Design:** [CIP-0065](../../cip/cip0065.md) · [REQ-0028](../../requirements/req0028_collapsed-deep-gp-lvm.md)  
**Core:** `CDeepGplvm` stacks an MRD leaf under a Bayesian GP-LVM parent that observes the leaf variational mean (collapsed VarDTC bound, one KL per layer).

This is **not** the supervised doubly stochastic deep GP ([deepgp.md](./deepgp.md) / CIP-0035). Use `DeepGPLVM` for unsupervised hierarchies (Damianou & Lawrence AISTATS 2013 §4.1); use `DeepGP` when inputs \(\mathbf{X}\) are observed.

## Build

```sh
make testDeepGplvm
./testDeepGplvm
```

## Python

```python
import gpc
import numpy as np

Ys = [np.random.randn(40, 3), np.random.randn(40, 2)]
m = gpc.models.DeepGPLVM(
    Ys, q_leaf=4, q_parent=2,
    num_inducing_leaf=15, num_inducing_parent=15,
)
m.optimize_staged(iters_leaf=100, iters_parent=100, iters_joint=50)
print(m.elbo())
print(m.leaf_latent_mean().shape, m.parent_latent_mean().shape)
```

## Notebook

Public Colab walkthrough (mat download for `hgplvmSampleDataTr1.mat`) is SheffieldML/notebook [CIP-000D](https://github.com/SheffieldML/notebook/blob/main/cip/cip000D.md), deferred until this façade ships in a GPyc release.
