"""CIP-005E: smoke tests for the IVM Python wrapper.

Checks construction, active-set selection, optimisation, prediction, and
the probability and noiseless output shapes.
"""
import numpy as np
import pytest

try:
    from gpc import IVM
    _HAVE_GPC = True
except ImportError:
    _HAVE_GPC = False

pytestmark = pytest.mark.skipif(not _HAVE_GPC, reason="gpc._gpc extension not built")


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(42)
    N = 20
    X = rng.standard_normal((N, 2))
    Y = (X[:, 0] > 0).astype(float).reshape(-1, 1)
    return X, Y


def test_ivm_construction(toy_data):
    X, Y = toy_data
    model = IVM(X, Y, kernel="rbf", num_active=5)
    assert model.n == len(X)
    assert model.input_dim == 2
    assert model.num_active == 5
    assert model.kernel_type == "rbf"


def test_ivm_select_points(toy_data):
    X, Y = toy_data
    model = IVM(X, Y, kernel="rbf", num_active=4)
    model.select_points()
    # Selection should complete without error; active set unchanged at 4.
    assert model.num_active == 4


def test_ivm_optimize(toy_data):
    X, Y = toy_data
    model = IVM(X, Y, kernel="rbf", num_active=4)
    model.optimize(kern_iters=5, noise_iters=5)


@pytest.mark.parametrize("kernel", ["rbf", "mlp"])
def test_ivm_predict_proba_shape(toy_data, kernel):
    X, Y = toy_data
    model = IVM(X, Y, kernel=kernel, num_active=4)
    model.select_points()
    Xt = X[:5]
    prob = model.predict_proba(Xt)
    assert prob.shape == (5, 1), f"Expected (5,1), got {prob.shape}"
    assert np.all(prob >= 0.0) and np.all(prob <= 1.0), "Probabilities must be in [0,1]"


def test_ivm_predict_noiseless_shape(toy_data):
    X, Y = toy_data
    model = IVM(X, Y, kernel="rbf", num_active=4)
    model.select_points()
    Xt = X[:5]
    mu, var = model.predict_noiseless(Xt)
    assert mu.shape == (5, 1), f"mu shape {mu.shape}"
    assert var.shape == (5, 1), f"var shape {var.shape}"
    assert np.all(var >= 0.0), "Predictive variance must be non-negative"


def test_ivm_linear_kernel(toy_data):
    X, Y = toy_data
    model = IVM(X, Y, kernel="linear", num_active=4)
    model.select_points()
    prob = model.predict_proba(X[:3])
    assert prob.shape == (3, 1)


def test_ivm_unknown_kernel(toy_data):
    X, Y = toy_data
    with pytest.raises(Exception):
        IVM(X, Y, kernel="periodic", num_active=4)


def test_ivm_unknown_crit(toy_data):
    X, Y = toy_data
    with pytest.raises(Exception):
        IVM(X, Y, select_crit="greedy_bad", num_active=4)


def test_ivm_num_active_capped(toy_data):
    X, Y = toy_data
    # Requesting more active points than N should be capped or raise.
    # The C++ side caps to min(10, N) when num_active > N.
    model = IVM(X, Y, kernel="rbf", num_active=len(X) + 1)
    assert model.num_active <= len(X)


def test_ivm_expected_copes_with_flipped_labels():
    """CIP-0072: 'entropy' seeks out wrong labels; 'expected' does not."""
    rng = np.random.default_rng(72)
    X = rng.standard_normal((1000, 2))
    truth = np.sin(2 * X[:, 0]) + X[:, 1] > 0
    flipped = np.arange(1000) % 10 == 0
    Y = np.where(truth != flipped, 1.0, -1.0)[:, None]
    error = {}
    for crit in ("entropy", "expected"):
        model = IVM(X, Y, num_active=100, select_crit=crit)
        model.select_points()
        error[crit] = np.mean((model.predict_proba(X).ravel() > 0.5) != truth)
    assert error["expected"] < 0.15
    assert error["expected"] < error["entropy"]


def test_ivm_unknown_crit_names_the_choices(toy_data):
    X, Y = toy_data
    with pytest.raises(Exception, match="expected"):
        IVM(X, Y, select_crit="greedy_bad", num_active=4)
