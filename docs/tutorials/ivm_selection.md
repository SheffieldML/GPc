# Choosing how the IVM selects its points

An IVM classifier keeps `num_active` of the training points. `select_crit` decides which. In short:

- **Don't rely on the default, `entropy`, if any labels may be wrong, or if you are learning the kernel parameters.** It often gives a useless model in both cases
- **Use `expected` when you can afford enough points.** It is then the most accurate
- **Use `random` when you can only afford a few.** It is the most reliable there
- **If unsure, fit both and compare them on held-out data**

```python
import numpy as np
import gpc

rng = np.random.default_rng(0)
X = rng.standard_normal((3000, 2))
y = np.where(np.sin(2 * X[:, 0]) + X[:, 1] > 0, 1, -1)
y = np.where(rng.random(3000) < 0.1, -y, y)  # one label in ten is wrong

for criterion in ("entropy", "random", "expected"):
    model = gpc.IVM(X[:2000], y[:2000], num_active=200, select_crit=criterion)
    model.optimize(kern_iters=30, noise_iters=0)
    p = model.predict_proba(X[2000:])[:, 0]
    error = np.mean(np.where(p > 0.5, 1, -1) != y[2000:])
    print(f"{criterion:8s}  error {error:.3f}  probabilities {p.min():.2f} to {p.max():.2f}")
```

```
entropy   error 0.492  probabilities 0.50 to 0.50
random    error 0.147  probabilities 0.03 to 0.96
expected  error 0.111  probabilities 0.00 to 1.00
```

The held-out labels are also 10% wrong, so an error of 0.1 is as good as it gets here.

## The criteria

| `select_crit` | Chooses next | Uses the labels of points not yet chosen |
|---|---|---|
| `entropy` (default) | the point whose label reduces the uncertainty most | yes |
| `expected` | the same, averaged over the label the model predicts | no |
| `random` | any point | no |

A label that contradicts the model is the most informative kind, so `entropy` looks for such points. If labels can be wrong, those are often the wrong ones: in one test they were 36% of the points chosen, from 10% of the data. `expected` chose 12%.

## How they compare

Mean error against the true boundary, two inputs, N about 2,000 to 5,000.

**Kernel parameters learnt** with `optimize` (16 data sets, N=2,000):

| Labels wrong | Points | `entropy` | `random` | `expected` |
|---|---|---|---|---|
| 0% | 25 | 0.497 | 0.119 | 0.253 |
| 0% | 50 | 0.448 | 0.074 | 0.069 |
| 0% | 100 | 0.468 | 0.045 | 0.008 |
| 0% | 200 |  | 0.021 | 0.001 |
| 10% | 25 | 0.482 | 0.185 | 0.256 |
| 10% | 50 | 0.468 | 0.138 | 0.254 |
| 10% | 100 | 0.486 | 0.072 | 0.147 |
| 10% | 200 |  | 0.055 | 0.039 |

`entropy` was not run with 200 points.

**Kernel parameters fixed** at suitable values (5 data sets, N=5,000):

| Labels wrong | Points | `entropy` | `random` | `expected` |
|---|---|---|---|---|
| 0% | 50 | 0.019 | 0.033 | 0.029 |
| 0% | 200 | 0.005 | 0.018 | 0.010 |
| 0% | 500 | 0.003 | 0.013 | 0.004 |
| 10% | 50 | 0.595 | 0.058 | 0.104 |
| 10% | 200 | 0.500 | 0.026 | 0.014 |
| 10% | 500 | 0.388 | 0.024 | 0.005 |

So `entropy` is a good choice in one case: clean labels and a kernel you already trust.

On three real data sets with learnt parameters, the pattern was similar: `expected` had the lowest mean error with 100 points, and `random` with 25. See the [real-data test](../../cip/cip0072/experiments/real_data/README.md).

## How many points is enough?

It depends on the problem. In the learnt examples above, `expected` overtook `random` at 50 to 100 points with clean labels, and between 100 and 200 with 10% wrong. Harder boundaries and more inputs will need more. With too few, `expected` often learns a lengthscale that is much too long. Increase `num_active` until the held-out error stops falling.

## Signs of trouble

- **Every probability is close to 0.5.** Learning has removed the signal from the kernel. This is how `entropy` usually fails
- **The held-out error is worse with the same settings on another split.** There are too few points, or the criterion is `entropy`

## Limits

- `expected` needs a probit likelihood (what `gpc.IVM` uses) or Gaussian noise. Other likelihoods, including the null-category model for semi-supervised learning, raise `NotImplementedError`
- The `ivm` command always uses `entropy`; there is no option to change it. Learning on the same kind of data with 100 points, it had errors of 25% to 28% with clean labels
- `expected` takes 1.3 to 1.8 times as long as the others to select points
- From C++, pass `CIvm::ENTROPY`, `CIvm::RANDOM` or `CIvm::EXPECTED` to the `CIvm` constructor

Background and measurements: [CIP-0072](../../cip/cip0072.md).
