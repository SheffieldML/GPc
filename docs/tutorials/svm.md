# Support vector machine

`gpc.SVM` trains a two-class support vector machine with any `gpc.kern` kernel. It is a non-probabilistic baseline for [`gpc.IVM`](./ivm_unitsquare.md) and [`gpc.GPClassification`](./cgp_ep_classification.md): the same kernel on the same data ([CIP-0071](../../cip/cip0071.md)).

```python
import numpy as np
import gpc

r = np.random.default_rng(0)
X = r.standard_normal((1000, 2))
y = np.where(np.sin(2 * X[:, 0]) + X[:, 1] > 0, 1, -1)

m = gpc.SVM(X[:800], y[:800], kernel=gpc.kern.RBF(2, lengthscale=0.8), C=1.0)
m.fit()
print(m)
print("test error:", np.mean(m.predict(X[800:]) != y[800:]))
```

## What it gives you

- `predict` returns labels as supplied. Any two distinct numbers will do; the larger is the positive class.
- `decision_function` returns signed values that are zero on the boundary. **They are not probabilities**, and there is no `predict_proba`. Use `gpc.IVM` or `gpc.GPClassification` when you need probabilities.
- `support_`, `support_vectors_`, `dual_coef_`, `intercept_` and `dual_objective_` describe the solution.
- `save` and `gpc.SVM.load` use a `.model` file. It holds the support vectors only, so a loaded model predicts but cannot be refitted.

## Choosing parameters

An SVM has no marginal likelihood, so there is no `optimize`. Choose `C` and the kernel's parameters by cross-validation, or learn the kernel with a GP and reuse it:

```python
errors = {}
for C in (0.1, 1.0, 10.0):
    for ell in (0.4, 0.8, 1.6):
        m = gpc.SVM(X[:600], y[:600], kernel=gpc.kern.RBF(2, lengthscale=ell), C=C).fit()
        errors[C, ell] = np.mean(m.predict(X[600:800]) != y[600:800])
C, ell = min(errors, key=errors.get)
```

- **`C` and the kernel variance do the same job.** Multiplying either by a constant gives the same labels, so keep the variance at 1 and choose `C`.
- **Coming from scikit-learn:** `gamma` is `1 / (2 * lengthscale**2)`.
- **A White kernel** adds to the diagonal of the training kernel matrix only. Here it acts as a quadratic penalty on points inside the margin, in addition to `C`.

## Speed

`fit(tol=1e-3, cache_mb=200, shrinking=True)` uses the algorithm of LIBSVM, as scikit-learn's `SVC` does. `cache_mb` and `shrinking` change the time taken, not the solution. [`bench/cip0071_svm`](../../bench/cip0071_svm/README.md) has the comparison with `SVC` and `gpc.IVM`. For the IVM, [the choice of `select_crit`](./ivm_selection.md) matters a great deal.

Radial, linear, polynomial and MLP kernels, and their sums, have a fast path. Products, ARD kernels and kernels with active dimensions work, but are slower per kernel row.

## From C++

```cpp
CSvm m(X, y, kern, 1.0); // copies the data and the kernel
m.fit();
m.predict(labels, Xtest);
m.toFile("svm.model");
```

Only two classes are supported; regression and class weights are not.
