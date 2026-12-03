"""CIP-0042 Phase 6: gpc.mappings and mean_function= on the models."""
import numpy as np
import pytest

import gpc
from gpc import mappings


def _data(n=30, q=2, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, q))
    A = np.array([[1.5], [-0.7]])[:q]
    Y = X @ A + 0.3 + 0.1 * rng.standard_normal((n, 1))
    return X, Y


def test_dimension_mismatch_names_both_dimensions():
    X, Y = _data()
    with pytest.raises(ValueError) as e:
        gpc.GPRegression(X, Y, mean_function=mappings.Linear(3, 1))
    msg = str(e.value)
    assert "3 -> 1" in msg and "input_dim 2" in msg and "output_dim 1" in msg
    with pytest.raises(ValueError, match="2 -> 2"):
        gpc.GPRegression(X, Y, mean_function=mappings.Linear(2, 2))


def test_composition_errors_and_plus():
    with pytest.raises(ValueError, match="Additive"):
        mappings.Linear(2, 1) + mappings.Linear(2, 2)
    with pytest.raises(ValueError, match="Compound"):
        mappings.Linear(2, 3).then(mappings.Linear(2, 1))
    add = mappings.Linear(2, 1) + mappings.Constant(2, 1, 0.5)
    assert isinstance(add, mappings.Additive)
    assert (add.input_dim, add.output_dim) == (2, 1)


def test_no_mean_unchanged_and_zero_mean_identical():
    X, Y = _data()
    base = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(2))
    zero = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(2),
                            mean_function=mappings.Linear(2, 1))
    assert base.objective() == zero.objective()
    Xt = np.random.default_rng(1).uniform(-2, 2, (5, 2))
    assert np.array_equal(base.predict(Xt)[0], zero.predict(Xt)[0])


def test_linear_mean_recovers_trend_and_extrapolates():
    X, Y = _data()
    m = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(2),
                         mean_function=mappings.Linear(2, 1))
    plain = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(2))
    m.optimize(100)
    plain.optimize(100)
    assert m.objective() < plain.objective()
    short = gpc.GPRegression(X, Y, kernel=gpc.kern.RBF(2))
    short.set_by_path('rbf.lengthscale', 0.5)
    A_paths = [p for p in m.param_paths() if p.startswith("mean_function.")]
    assert len(A_paths) == 2
    A = np.array([m.get_by_path(p) for p in A_paths])
    assert np.allclose(A, [1.5, -0.7], atol=0.15)
    # An RBF-only model reverts to zero away from the data; the mean does not.
    far = np.array([[8.0, -8.0]])
    truth = (far @ np.array([[1.5], [-0.7]]) + 0.3)[0, 0]
    assert abs(m.predict(far)[0][0, 0] - truth) < 2.0
    assert abs(short.predict(far)[0][0, 0] - truth) > 10.0


def test_additive_mean_values_and_paths():
    X, Y = _data()
    mean = mappings.Linear(2, 1, A=[[1.5], [-0.7]]) + mappings.Constant(2, 1, 0.3)
    m = gpc.GPRegression(X, Y, mean_function=mean)
    Xt = np.random.default_rng(2).uniform(-1, 1, (4, 2))
    expect = Xt @ np.array([[1.5], [-0.7]]) + 0.3
    assert np.allclose(m.mean_function_values(Xt), expect)
    with pytest.raises(ValueError, match="columns"):
        m.mean_function_values(np.zeros((2, 3)))
    plain = gpc.GPRegression(X, Y)
    with pytest.raises(gpc.GpcError, match="no mean"):
        plain.mean_function_values(Xt)


def test_every_mapping_runs_and_improves_nothing_breaks():
    X, Y = _data(q=1)
    Z = np.linspace(-2, 2, 4)[:, None]
    maps = [
        mappings.Constant(1, 1, 0.1),
        mappings.Linear(1, 1),
        mappings.Identity(1),
        mappings.MLP(1, 1, hidden_dim=2),
        mappings.PiecewiseLinear(1, 1, values=[0.0, 1.0, 0.5], breaks=[-2.0, 0.0, 2.0]),
        mappings.Kernel(1, 1, Z, gpc.kern.RBF(1)),
        mappings.Linear(1, 1).then(mappings.Constant(1, 1, 0.2)),
    ]
    Xt = np.array([[0.4], [1.1]])
    for mp in maps:
        m = gpc.GPRegression(X, Y, mean_function=mp)
        assert np.isfinite(m.objective())
        mu, var = m.predict(Xt)
        assert np.all(np.isfinite(mu)) and np.all(var > 0)


def test_sparse_fitc_with_inducing_equal_data_matches_ftc():
    X, Y = _data(n=20, q=1)
    mean = mappings.Linear(1, 1, A=[[0.8]])
    ftc = gpc.GPRegression(X, Y, mean_function=mean)
    sp = gpc.SparseGPRegression(X, Y, X.copy(), approx="fitc", mean_function=mean)
    Xt = np.linspace(-2, 2, 7)[:, None]
    assert np.allclose(ftc.predict(Xt)[0], sp.predict(Xt)[0], atol=1e-3)
    assert abs(ftc.objective() - sp.objective()) < 1e-2 * (1 + abs(ftc.objective()))


@pytest.mark.parametrize("inference", ["ep", "laplace"])
def test_classification_with_mean(inference):
    rng = np.random.default_rng(3)
    X = rng.uniform(-2, 2, (40, 1))
    Y = (X[:, :1] + 0.4 * rng.standard_normal((40, 1)) > 0).astype(float)
    m = gpc.GPClassification(X, Y, inference=inference,
                             mean_function=mappings.Linear(1, 1))
    f0 = m.objective()
    m.optimize(30)
    assert m.objective() <= f0 + 1e-9
    p = m.predict_proba(np.array([[-2.0], [2.0]]))
    assert p[0, 0] < 0.5 < p[1, 0]
    with pytest.raises(ValueError):
        gpc.GPClassification(X, Y, inference=inference, mean_function=mappings.Linear(2, 1))


def test_bad_spec_and_type():
    X, Y = _data()
    with pytest.raises(TypeError):
        gpc.GPRegression(X, Y, mean_function="linear")
    with pytest.raises(ValueError, match="positive"):
        mappings.Linear(0, 1)
