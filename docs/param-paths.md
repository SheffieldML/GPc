# GPy-like parameter paths (CIP-0014)

Path get/set is a façade over indexed `setParam` / `getParam`. Canonical leaf and component names match GPy/`paramz` where the parameterisation allows. Indexed APIs and stream I/O stay authoritative; the façade is not on the SCG hot path.

**Design**: [CIP-0014](../cip/cip0014.md) · **Requirement**: [REQ-0008](../requirements/req0008_gpy-like-parameter-access.md)

## Kernel paths

| Path | Object | Notes |
|------|--------|-------|
| `lengthscale` / `variance` | atomic `CKern` | RBF/EQ/Exp convert `lengthscale` ↔ stored `inverseWidth` |
| `inv_lengthscale` / `inverseWidth` | atomic RBF/EQ/Exp | set/get in GPc storage units (no conversion) |
| `ExpQuad.lengthscale`, `ExpQuad.variance` | `CEqKern` / compound | GPy ExpQuad lengthscale-first SE (CIP-0024); stream type `eq`; same maths as RBF |
| `rbf.variance`, `rbf_1.…` | `CCmpndKern` | GPy component labels; `_k` for duplicates |
| `tensor.rbf.…`, `indexwhite.…` | ICM + `indexwhite` cmpnd | Nested child labels; own-type prefixes (`cmpnd.` / `tensor.`) strip only on that root type |
| `weight_variance` / `bias_variance` | MLP | GPy spelling; legacy camelCase aliases accepted |
| `variance` | MLP | π/2 times the stored value, as GPy's covariance has a factor 2/π ([CIP-0070](../cip/cip0070.md)) |
| `scale` / `bias` | Poly | GPy spelling; `weight_variance` / `bias_variance` accepted |
| `power` | RatQuad | alias of stored `alpha` |

`paramPaths()` lists GPy canonical names. Ambiguous or missing paths throw `ndlexceptions::Error`.

Runtime constraints by path: `constrainPositive`, `constrainZeroOne`, `constrainNone` (via `replaceTransform` / clear).

## Model paths (`CGp`)

| Path | Notes |
|------|-------|
| `kern.…` or bare compound path | Delegates to `pkern` (optional `kern.` prefix) |
| `beta` | Sparse approximations only |
| `scale.j` | When output scales are learnt |

`fix` / `unfix` / `isFixed` use the same path grammar. Fix masks are not stream-persisted yet; loads default to all free.

## Structured display (CIP-001E)

`CGp` / `CKern` / `CNoise` expose `describe()` → `ModelDescription` (path rows in GPy units, transform/fix flags). `display(ostream&)` formats that structure; `CGp::display` writes only to the passed stream. Live optimiser redraw uses the same snapshot ([optimisers.md](./optimisers.md) progress observers).

## CLI

```bash
gp learn -k rbf -P rbf.variance=1.0 -P rbf.lengthscale=2.0 examples/sinc.svml sinc.model
gp learn -k eq -P ExpQuad.lengthscale=2.0 -P ExpQuad.variance=1.0 examples/sinc.svml sinc_eq.model
```

`-P` / `--set path=value` is repeatable and applied after the model is built. Prefer `-k eq` with `ExpQuad.*` paths when matching GPy ExpQuad parameterisation; `-k rbf` remains the historical MATLAB-style default.

## Parameter tying ([CIP-0050](../cip/cip0050.md))

Path-based ties live at the `COptimisable` boundary: pack one free coordinate per tie group, broadcast on `setOptParams`, and sum gradients into the canonical member. Prefer this over a `paramz`-style `tie_to` graph.

```python
m.tie("rbf.lengthscale", "rbf_1.lengthscale")
m.untie("rbf_1.lengthscale")
m.ties()  # list of path tuples
```

Invariants refuse fixed↔free mixes and incompatible transforms. HMC and Adam honour the reduced free vector. Streams may carry an optional tie section.

## ParameterTree (CIP-005F)

`gpc.core.ParameterTree` is a GPy 1.20-shaped snapshot of the parameters. It does not replace path get/set.

```python
import gpc

k = gpc.kern.RBF(1) + gpc.kern.White(1)
tree = k.parameter_tree()
vec = tree.flatten()                 # unconstrained free coordinates
constrained = tree.unflatten(vec)    # leaf name → values; does not mutate k

m = gpc.models.GPRegression(X, Y, kernel=k)
mt = m.parameter_tree()
assert mt.flatten().shape == m.opt_params().shape
mt["rbf.lengthscale"]                # the lengthscale, not the stored inverse square
```

Models with a tree: `GPRegression`, `SparseGPRegression`, `CSvgp` and `SVGP` ([CIP-0069](../cip/cip0069.md)).

- **Leaves** hold every stored value, including fixed and tied ones, in the units the name states. Bounds are in the same units.
- **`flatten()`** is the optimiser vector: stored coordinates, transformed, with fixed parameters left out and one entry per tie group.
- **Names** are the model paths without `kern.`: `rbf.lengthscale`, `likelihood.variance`, `mean_function.linmap.A`, `inducing_inputs`, `inducing.window_width`. Sparse models store `beta`; the leaf is its inverse, the noise variance.
- **`aliases`** maps each tied follower to the parameter it follows.
- An SVGP tree leaves out the variational parameters.

Leaf values agree with GPy 1.20 by name, and the same values give the same covariance ([CIP-0070](../cip/cip0070.md)).

`GPRegression` and `SparseGPRegression` also have `parameter_gradients()`: a dictionary with the gradient of the log likelihood for every leaf, in the same names, shapes and units.

JAX pytree registration is optional: if JAX is importable, `ParameterTree` flattens to the optimiser vector. `paramz` attribute graphs remain a non-goal.

## Checks

```bash
make testParamPaths && ./testParamPaths
make USE_MATIO=1 testCGp && ./testCGp   # includes testFixMask / testModelPaths
```
