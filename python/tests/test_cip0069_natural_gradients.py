"""CIP-0069 Phase 3: ``parameter_gradients()``, by leaf name in natural units.

Checked against central differences through the public API and, when it is
installed, against GPy 1.20.
"""

from __future__ import annotations

import numpy as np
import pytest

import gpc

RNG = np.random.default_rng(0)
X = np.sort(RNG.uniform(0.0, 10.0, (40, 1)), axis=0)
Y = np.sin(X) + 0.1 * RNG.normal(size=X.shape)
Z = np.linspace(0.0, 10.0, 6)[:, None]


def _kernel():
    return gpc.kern.RBF(1, 1.3, 0.7) + gpc.kern.Exponential(1, 0.5, 2.0)


def _model(approx, kernel=None, **options):
    kernel = _kernel() if kernel is None else kernel
    if approx == "dense":
        return gpc.GPRegression(X, Y, kernel=kernel, **options)
    return gpc.SparseGPRegression(X, Y, Z, kernel=kernel, approx=approx, **options)


def _assert_scalars_match_differences(m, tol=1e-6, h=1e-5):
    """Move each value by its path; inducing inputs have none and are checked elsewhere."""
    grads = m.parameter_gradients()
    checked = set()
    for path in m.param_paths():
        name = path[5:] if path.startswith("kern.") else path
        if name not in grads or grads[name].size != 1:
            continue
        value = m.get_by_path(path)
        m.set_by_path(path, value * (1 + h))
        up = m.objective()
        m.set_by_path(path, value * (1 - h))
        down = m.objective()
        m.set_by_path(path, value)
        assert grads[name].item() == pytest.approx(-(up - down) / (2 * h * value), rel=tol, abs=tol), name
        checked.add(name)
    missing = {n for n, g in grads.items() if g.size == 1} - checked
    assert missing <= {"likelihood.variance"} and len(checked) > 1


def _transform_factor(kind, value):
    """dx/da for the transforms that parameter trees report, with x in natural units."""
    if kind.startswith("bounded:"):
        lo, hi = (float(b) for b in kind[8:].split(","))
        return (value - lo) * (hi - value) / (hi - lo)
    assert kind == "exp"
    return value


APPROX = ["dense", "dtc", "fitc", "dtcvar", "pep"]


@pytest.mark.parametrize("approx", APPROX)
def test_names_shapes_and_values(approx):
    m = _model(approx)
    grads = m.parameter_gradients()
    leaves = m.parameter_tree().leaves
    assert list(grads) == [leaf.name for leaf in leaves]
    assert all(grads[leaf.name].shape == leaf.shape for leaf in leaves)
    _assert_scalars_match_differences(m)


@pytest.mark.parametrize("approx", APPROX)
def test_priors_are_included_once(approx):
    """Sparse models used to add a kernel prior's gradient twice."""
    m = _model(approx)
    m.set_prior("rbf.lengthscale", "gamma", 2.0, 3.0)
    m.set_prior("Exponential.variance", "gamma", 2.0, 3.0)
    m.set_prior("likelihood.variance", "gamma", 2.0, 3.0)
    _assert_scalars_match_differences(m)
    assert m.checkgrad(tolerance=1e-5)


@pytest.mark.parametrize("inducing", ["weightspace", "hermite"])
def test_priors_with_other_inducing_families(inducing):
    """These left the prior on a compound kernel out of the gradient."""
    m = gpc.SparseGPRegression(X, Y, Z, kernel="mlp", inducing=inducing)
    m.set_prior("mlp.variance", "gamma", 2.0, 3.0)
    m.set_prior("mlp.weight_variance", "gamma", 2.0, 3.0)
    _assert_scalars_match_differences(m)
    assert m.checkgrad(tolerance=1e-4)


@pytest.mark.parametrize("approx", ["dense", "dtcvar"])
def test_projection_gives_the_optimiser_gradient(approx):
    m = _model(approx)
    m.tie("rbf.variance", "Exponential.variance")
    m.fix("rbf.lengthscale")
    m.constrain_bounded("Exponential.lengthscale", 0.1, 5.0)
    tree, grads = m.parameter_tree(), m.parameter_gradients()
    leaves = {leaf.name: leaf for leaf in tree.leaves}
    projected = {}
    for name, leaf in leaves.items():
        if leaf.fixed.all():
            continue
        g = grads[name].ravel().copy()
        for kind, idx in leaf.transforms:
            g[idx] *= [_transform_factor(kind, v) for v in leaf.values[idx]]
        owner = tree.aliases.get(name, name)
        projected[owner] = projected.get(owner, 0.0) + g
    expected = dict(zip(m.opt_param_names(), m.log_likelihood_gradient()))
    assert projected["rbf.variance"].item() == pytest.approx(expected["kern.rbf.variance"], rel=1e-12)
    # Stored inverted (a lengthscale, and beta), so the transform runs the other way.
    assert -projected["Exponential.lengthscale"].item() == pytest.approx(
        expected["kern.Exponential.inv_lengthscale"] * _reflect(m), rel=1e-9)
    sign = 1.0 if approx == "dense" else -1.0
    noise = expected["likelihood.variance" if approx == "dense" else "beta"]
    assert sign * projected["likelihood.variance"].item() == pytest.approx(noise, rel=1e-12)
    if approx != "dense":
        centres = [v for n, v in expected.items() if n.startswith("inducing_inputs.")]
        np.testing.assert_allclose(grads["inducing_inputs"].ravel(), centres, rtol=1e-12)
    # Three parameters, or two and the inducing inputs, are left out of or merged in the vector.
    assert len(expected) == sum(g.size for g in projected.values())


def _reflect(m):
    """Bounds act on the stored inverse, so the two bounded coordinates differ by this factor."""
    ell, lo, hi = m.get_by_path("Exponential.lengthscale"), 0.1, 5.0
    s, slo, shi = 1 / ell, 1 / hi, 1 / lo
    stored = (s - slo) * (shi - s) / (shi - slo)
    return ((ell - lo) * (hi - ell) / (hi - lo)) * (s / ell) / stored


def test_fixed_and_tied_parameters_keep_their_own_entries():
    m = _model("dtcvar")
    before = m.parameter_gradients()
    m.fix("rbf.lengthscale")
    m.tie("rbf.variance", "Exponential.variance")
    m.untie("Exponential.variance")
    m.set_by_path("Exponential.variance", 0.5)
    after = m.parameter_gradients()
    for name in before:
        np.testing.assert_allclose(after[name], before[name], rtol=1e-9)


def test_width_gradient_does_not_depend_on_learning_it():
    options = {"kernel": "mlp", "inducing": "weightspace"}
    held = gpc.SparseGPRegression(X, Y, Z, **options)
    learnt = gpc.SparseGPRegression(X, Y, Z, learn_window_width=True, **options)
    n = held.opt_params().size
    a, b = (m.parameter_gradients()["inducing.window_width"] for m in (held, learnt))
    np.testing.assert_allclose(a, b, rtol=1e-12)
    assert held.opt_params().size == n
    _assert_scalars_match_differences(held)


def test_a_mean_function_gradient_has_its_leaf_shape():
    X2 = np.column_stack([X[:, 0], np.cos(X[:, 0])])
    m = gpc.GPRegression(X2, Y, kernel=gpc.kern.RBF(2), mean_function=gpc.mappings.Linear(2, 1))
    (g,) = [v for n, v in m.parameter_gradients().items() if n.startswith("mean_function.")]
    assert g.shape == (2, 1)
    np.testing.assert_allclose(g.ravel(), m.log_likelihood_gradient()[-2:], rtol=1e-12)


@pytest.mark.parametrize("approx", ["dense", "dtcvar"])
def test_evaluation_leaves_no_trace(approx):
    m = _model(approx)
    x, first = m.opt_params(), m.parameter_gradients()
    m.set_opt_params(x + 0.3)
    assert not np.allclose(m.parameter_gradients()["rbf.variance"], first["rbf.variance"])
    m.set_opt_params(x)
    m.log_likelihood_gradient()
    again = m.parameter_gradients()
    for name in first:
        np.testing.assert_allclose(again[name], first[name], rtol=1e-9)


def test_sparse_ep_does_not_use_beta():
    labels = np.where(Y > 0, 1.0, -1.0)
    m = gpc.models.SparseGPClassification(X, labels, num_inducing=6, kernel=gpc.kern.RBF(1), inference="ep")
    m.ep_inference = False
    m.log_likelihood_gradient()  # leaves a gradient for beta behind
    m.ep_inference = True
    assert m.opt_param_names()[-1] == "beta"
    assert m.log_likelihood_gradient()[-1] == 0.0
    assert m.parameter_gradients()["likelihood.variance"] == 0.0


def test_a_prior_on_a_tied_parameter_counts_once_per_member():
    """GPy counts it once for the group; put it on one member to match."""

    def objective(*with_prior):
        m = _model("dense", gpc.kern.RBF(1, 1.3, 0.7) + gpc.kern.RBF(1, 1.3, 2.0))
        m.tie("rbf.variance", "rbf_1.variance")
        for path in with_prior:
            m.set_prior(path, "gamma", 2.0, 3.0)
        assert m.checkgrad(tolerance=1e-5)
        return m.objective()

    none = objective()
    one = objective("rbf.variance") - none
    assert objective("rbf_1.variance") - none == pytest.approx(one, rel=1e-9)
    assert objective("rbf.variance", "rbf_1.variance") - none == pytest.approx(2 * one, rel=1e-9)


# Name in GPy's kernel module, and arguments that both libraries take.
KERNELS = {
    "RBF": dict(variance=1.3, lengthscale=0.7),
    "Exponential": dict(variance=1.3, lengthscale=0.7),
    "Matern32": dict(variance=1.3, lengthscale=0.7),
    "RatQuad": dict(variance=1.3, lengthscale=0.7, power=1.7),
    "MLP": dict(variance=1.3, weight_variance=1.4, bias_variance=0.6),
    "StdPeriodic": dict(variance=1.3, period=4.0, lengthscale=0.7),
}


def _gpy():
    GPy = pytest.importorskip("GPy")
    if tuple(int(v) for v in GPy.__version__.split(".")[:2]) < (1, 20):
        pytest.skip("needs GPy 1.20")
    return GPy


def _gpy_gradients(m):
    """{gpc leaf name: GPy gradient}, with GPy's outer names removed."""
    m.objective_function()
    out = {}
    for leaf in m.parameter_tree.leaves:
        parts = leaf.name.split(".")
        param = m
        for part in parts[1:]:
            param = getattr(param, part.replace(" ", "_"))
        name = ".".join(p for p in parts[1:] if p != "sum")
        name = {"Gaussian_noise.variance": "likelihood.variance", "inducing inputs": "inducing_inputs"}.get(name, name)
        out[name.replace("inducing inputs", "inducing_inputs")] = np.array(param.gradient)
    return out


def _compare(ours, theirs):
    assert set(ours) == set(theirs)
    for name in ours:
        scale = max(1.0, np.abs(theirs[name]).max())
        np.testing.assert_allclose(ours[name], theirs[name].reshape(ours[name].shape), atol=1e-5 * scale, rtol=0, err_msg=name)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("name", KERNELS)
def test_gradients_match_gpy(name, sparse):
    GPy = _gpy()
    ours = _model("dtcvar" if sparse else "dense", getattr(gpc.kern, name)(1, **KERNELS[name]))
    ours.set_by_path("beta" if sparse else "likelihood.variance", 5.0 if sparse else 0.2)
    k = getattr(GPy.kern, name)(1, **KERNELS[name])
    if sparse:
        theirs = GPy.models.SparseGPRegression(X, Y, k, Z=Z.copy())
        theirs.likelihood.variance = 0.2
        if name == "MLP":
            # K_uu is ill conditioned, so GPy's jitter shows; GPc adds none here.
            theirs.inference_method.const_jitter = 1e-12
            # GPy may hold gradients from before these changes. Changing the kernel clears them.
            theirs.kern.variance = 2.0
            theirs.kern.variance = 1.3
    else:
        theirs = GPy.models.GPRegression(X, Y, k, noise_var=0.2)
    _compare(ours.parameter_gradients(), _gpy_gradients(theirs))


def test_sparse_mlp_gradient():
    m = _model("dtcvar", gpc.kern.MLP(1, **KERNELS["MLP"]))
    x, h, fd = m.opt_params(), 1e-5, []
    for i in range(len(Z)):
        e = np.zeros(x.size)
        e[i] = h
        m.set_opt_params(x + e)
        up = m.objective()
        m.set_opt_params(x - e)
        fd.append(-(up - m.objective()) / (2 * h))
    m.set_opt_params(x)
    np.testing.assert_allclose(m.parameter_gradients()["inducing_inputs"].ravel(), fd, atol=1e-6)
    _assert_scalars_match_differences(m)


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
def test_gradients_match_gpy_with_a_tie_and_a_fix(sparse):
    GPy = _gpy()
    ours = _model("dtcvar" if sparse else "dense", gpc.kern.RBF(1, 1.3, 0.7) + gpc.kern.Matern32(1, 1.3, 2.0))
    ours.set_by_path("beta" if sparse else "likelihood.variance", 5.0 if sparse else 0.2)
    ours.tie("rbf.variance", "Mat32.variance")
    ours.fix("rbf.lengthscale")
    k = GPy.kern.RBF(1, 1.3, 0.7) + GPy.kern.Matern32(1, 1.3, 2.0)
    theirs = GPy.models.SparseGPRegression(X, Y, k, Z=Z.copy()) if sparse else GPy.models.GPRegression(X, Y, k)
    theirs.likelihood.variance = 0.2
    names = [leaf.name.split(".", 1)[1] for leaf in theirs.parameter_tree.leaves]
    a, b = (next(n for n in names if n.endswith(e)) for e in ("rbf.variance", "Mat32.variance"))
    theirs.tie_to(b, a)
    theirs.kern.rbf.lengthscale.fix(warning=False)
    _compare(ours.parameter_gradients(), _gpy_gradients(theirs))
