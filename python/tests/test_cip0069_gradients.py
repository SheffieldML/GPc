"""CIP-0069 Phase 2: the optimiser-vector gradient and ``checkgrad``.

Every entry is compared with central differences through the public API. The
limits are set here and do not rely on ``checkgrad``'s default, which is too
loose to have caught the single-precision transpose fixed in #285.
"""

from __future__ import annotations

import numpy as np
import pytest

import gpc

# Error relative to the largest entry. A central difference has O(h^2) truncation and
# about eps * |f| / h rounding error: below 1e-9 for the regression models here.
FD_STEP = 1e-4
FD_TOL = 1e-8


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = np.sort(rng.uniform(0.0, 10.0, (n, 1)), axis=0)
    Y = np.sin(X) + 0.1 * rng.normal(size=X.shape)
    return X, Y


def _fd_gradient(m, step=FD_STEP):
    x = m.opt_params()
    g = np.empty(x.size)
    for i in range(x.size):
        e = np.zeros(x.size)
        e[i] = step
        m.set_opt_params(x + e)
        hi = m.objective()
        m.set_opt_params(x - e)
        lo = m.objective()
        g[i] = -(hi - lo) / (2.0 * step)
    m.set_opt_params(x)
    return g


def _fd_error(m):
    g = m.log_likelihood_gradient()
    assert g.shape == m.opt_params().shape
    assert len(m.opt_param_names()) == g.size
    return np.max(np.abs(g - _fd_gradient(m))) / np.max(np.abs(g))


def _sparse(approx, M, inducing_fixed=True, n=300, width=1.0):
    """RBF model whose lengthscale is ``width`` times the inducing spacing."""
    X, Y = _data(n)
    Z = np.linspace(0.0, 10.0, M)[:, None]
    k = gpc.kern.RBF(1, variance=1.3, lengthscale=width * 10.0 / (M - 1))
    return gpc.SparseGPRegression(
        X, Y, Z, kernel=k, approx=approx, inducing_fixed=inducing_fixed
    )


def test_dense_gradient():
    X, Y = _data(80)
    m = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1, variance=1.3, lengthscale=0.8))
    assert m.opt_param_names() == [
        "kern.rbf.inv_lengthscale", "kern.rbf.variance", "likelihood.variance"
    ]
    assert _fd_error(m) < FD_TOL


# The blocked Cholesky adjoint starts above M=128, so test both sides. Width 2.3 makes K_uu
# ill conditioned (about 1e11), which is where rounding in the adjoint shows: with #285
# reverted the M=100 cases fail (1e-7 to 3e-6), while well-conditioned ones still pass. Much wider and
# K_uu needs jitter that scales with the variance, which the gradient leaves out (3e-7).
@pytest.mark.parametrize("width", [1.0, 2.3])
@pytest.mark.parametrize("M", [100, 200])
@pytest.mark.parametrize("approx", ["dtc", "fitc", "dtcvar", "pep"])
def test_sparse_gradient(approx, M, width):
    assert _fd_error(_sparse(approx, M, width=width)) < FD_TOL


@pytest.mark.parametrize("approx", ["dtc", "fitc", "dtcvar", "pep"])
def test_sparse_gradient_with_free_inducing_inputs(approx):
    m = _sparse(approx, 12, inducing_fixed=False, n=60)
    names = m.opt_param_names()
    assert names[:2] == ["inducing_inputs.0.0", "inducing_inputs.1.0"]
    assert names[-1] == "beta"
    assert _fd_error(m) < FD_TOL


@pytest.mark.parametrize(
    "options",
    [
        {"kernel": "mlp", "inducing": "weightspace", "learn_window_width": True},
        {"kernel": "mlp", "inducing": "weightspace", "learn_window_widths": True, "odd_parity": True},
        {"kernel": "mlp", "inducing": "hermite"},
    ],
    ids=["weightspace", "weightspace-odd-untied", "hermite"],
)
def test_other_inducing_families(options):
    X, Y = _data(60)
    m = gpc.SparseGPRegression(X, Y, np.linspace(0.0, 10.0, 6)[:, None], **options)
    names = m.opt_param_names()
    assert len(names) == len(set(names)) == m.opt_params().size
    assert any(n.startswith("inducing.window_width") for n in names) == (
        options["inducing"] != "hermite"
    )
    assert _fd_error(m) < 1e-5


def test_raw_snapshot_with_a_tie():
    X, Y = _data(60)
    k = gpc.kern.RBF(1, lengthscale=0.7) + gpc.kern.RBF(1, variance=0.5, lengthscale=2.0)
    m = gpc.SparseGPRegression(X, Y, np.linspace(0.0, 10.0, 8)[:, None], kernel=k, inducing_fixed=True)
    m.tie("rbf.lengthscale", "rbf_1.lengthscale")
    raw = m.raw_opt_params()
    assert np.allclose(np.log(raw), m.opt_params(), rtol=1e-12)
    m.set_raw_opt_params(raw * 1.1)
    assert m.get_by_path("rbf.lengthscale") == m.get_by_path("rbf_1.lengthscale")
    assert np.array_equal(m.raw_opt_params(), raw * 1.1)


def test_names_give_the_stored_value():
    m = _sparse("dtcvar", 10)
    for name, value in zip(m.opt_param_names(), m.opt_params()):
        assert np.isclose(np.log(m.get_by_path(name)), value, rtol=1e-12)


def test_ties_and_fixes_reduce_the_gradient():
    X, Y = _data(60)
    k = gpc.kern.RBF(1, lengthscale=0.7) + gpc.kern.RBF(1, variance=0.5, lengthscale=2.0)
    m = gpc.GPRegression(X, Y, kernel=k)
    m.tie("rbf.lengthscale", "rbf_1.lengthscale")
    m.fix("rbf_1.variance")
    assert m.opt_param_names() == [
        "kern.rbf.inv_lengthscale", "kern.rbf.variance", "likelihood.variance"
    ]
    assert _fd_error(m) < FD_TOL


def test_gradient_includes_priors():
    X, Y = _data(40)
    m = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
    before = m.log_likelihood_gradient()
    m.set_prior("rbf.variance", "gamma", 2.0, 3.0)
    assert not np.allclose(m.log_likelihood_gradient(), before)
    assert _fd_error(m) < FD_TOL


def test_gradient_with_mean_function():
    X, Y = _data(40)
    m = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1), mean_function=gpc.mappings.Constant(1, 1, 0.3))
    assert m.opt_param_names()[-1].startswith("mean_function.")
    assert _fd_error(m) < FD_TOL


def test_statespace_gradient_is_one_dimensional():
    X, Y = _data(40)
    m = gpc.models.StateSpace(X, Y, kernel=gpc.kern.sde_Matern32(1), noise_variance=0.1)
    assert m.opt_param_names()[-1] == "likelihood.variance"
    x = m.opt_params()
    m.set_opt_params(x + 0.1)
    assert np.allclose(m.opt_params(), x + 0.1)
    assert _fd_error(m) < 1e-6
    with pytest.raises(gpc.GpcError):
        m.set_opt_params(x[:-1])


@pytest.mark.parametrize("verbose", [False, True])
def test_checkgrad_passes_and_restores(verbose, capsys):
    m = _sparse("dtcvar", 10, inducing_fixed=False, n=50)
    x = m.opt_params()
    assert m.checkgrad(verbose=verbose, tolerance=1e-4) is True
    assert np.allclose(m.opt_params(), x, rtol=1e-14)
    out = capsys.readouterr().out
    assert ("inducing_inputs.0.0" in out) == verbose


@pytest.mark.parametrize("verbose", [False, True])
def test_checkgrad_detects_a_wrong_gradient(verbose, monkeypatch):
    X, Y = _data(50)
    m = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
    right = m.log_likelihood_gradient
    monkeypatch.setattr(m, "log_likelihood_gradient", lambda: right() * 1.01, raising=False)
    assert m.checkgrad(verbose=verbose) is False


def test_checkgrad_restores_exactly_where_a_raw_snapshot_exists():
    X, Y = _data(50)
    Z = np.linspace(0.0, 10.0, 6)[:, None]
    m = gpc.SparseGPRegression(X, Y, Z, kernel="mlp", inducing="weightspace")
    raw, f = m.raw_opt_params(), m.objective()
    m.checkgrad()
    assert np.array_equal(m.raw_opt_params(), raw)
    assert m.objective() == f


def test_checkgrad_restores_after_an_error(monkeypatch):
    X, Y = _data(50)
    m = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
    x = m.opt_params()

    def fail():
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(m, "objective", fail, raising=False)
    with pytest.raises(RuntimeError):
        m.checkgrad()
    assert np.allclose(m.opt_params(), x, rtol=1e-14)
