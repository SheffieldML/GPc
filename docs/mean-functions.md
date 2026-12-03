# Mean functions

**Design**: [CIP-0042](../cip/cip0042.md) · **Requirement**: [REQ-001A](../requirements/req001A_deep-gaussian-processes.md) (deep-GP skip paths)

A mean function \(\mu(\mathbf x)\) replaces the zero-mean prior \(f\sim\mathcal{GP}(0,k)\) with \(f\sim\mathcal{GP}(\mu,k)\). GPc follows GPy: the model sees \(\mathbf y-\mu(\mathbf X)\) (after the stored bias and scale), predictions add \(\mu(\mathbf X_*)\) back, and the mean parameters join the optimiser vector after the kernel and noise parameters. They appear in `paramPaths()` under the `mean_function.` prefix. A model with no mean function takes exactly the code path it took before.

## Python

```python
import gpc
from gpc import mappings

mean = mappings.Linear(2, 1) + mappings.Constant(2, 1)   # + builds an Additive mapping
m = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(2), mean_function=mean)
m.optimize(100)
m.mean_function_values(Xtest)                            # mu(Xtest)
```

`mean_function=` is accepted by `GPRegression`, `SparseGPRegression` (`approx="dtcvar"`, `"dtc"` or `"fitc"`) and `GPClassification` (EP and Laplace). A mean whose dimensions disagree with the data raises `ValueError` naming both shapes.

| `gpc.mappings` | GPy | Parameters |
|---|---|---|
| `Constant(q, D, value)` | `Constant` | `D` |
| `Linear(q, D, A=None)` | `Linear` | `q D` (row-major, GPy order) |
| `Identity(q)` | `Identity` | none |
| `MLP(q, D, hidden_dim)` | `MLP` | weights and biases; random start |
| `PiecewiseLinear(1, 1, values, breaks)` | `PiecewiseLinear` | none |
| `Kernel(q, D, Z, kernel)` | `Kernel` | `|Z| D` |
| `a + b` | `Additive` | those of `a` and `b` |
| `a.then(b)` | `Compound` | those of `a` and `b` |

`gpc.plot.plot_1d` draws the mean contribution as a dashed line when the model has one.

## Supported combinations

| Approximation | Mean function |
|---|---|
| FTC Gaussian | supported |
| DTCVAR, DTC, FITC, PITC | supported (not with a learnt output scale) |
| SVGP | supported with point inducing; \(f=\mu(\mathbf x)+\mathbf a(\mathbf x)^\top\mathbf v\) with whitened \(q(\mathbf v)\) |
| EP, Laplace (scalar and block, for example softmax) | supported; the mode is \(\mathbf f=\boldsymbol\mu+\mathbf K\mathbf a\) |
| `optimiseX` (latent-variable models) | refused with a typed error |

Unsupported combinations raise a `NotImplementedError`-class error naming the combination; they never fall back silently.

## Interchange (schema 0.1 extension)

A `mean` node that names `input_dim` is a function mean. `mean.constant`, `mean.linear` (`weights`, one row per input dimension), `mean.identity`, and nested `mean.additive` / `mean.compound` (`parts`) are supported. A `mean.constant` with only a `value` keeps its earlier meaning, a stored bias. `mean` and `normalizer` stay exclusive. The reader names the offending field and both shapes on a mismatch. This extension needs agreement in the gp-scuderia schema (REQ-000A) before it is treated as part of the format.

## Verification

- GPy fixtures (`scripts/gen_mean_fixtures.py`, `testdata/mean/`) for FTC, DTCVAR, SVGP and EP; the Laplace reference is an independent Newton solve because GPy asserts on a Laplace mean.
- `checkGradients` and finite differences for every mapping and approximation.
- A zero mean is bit-identical to no mean in every engine.
- GPy's VarDTC `dL_dm` is wrong (GPy#1343); GPc agrees with the correct DTCVAR gradient instead.
