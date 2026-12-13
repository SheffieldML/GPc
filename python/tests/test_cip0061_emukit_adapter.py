"""CIP-0061: GPcModelWrapper unit tests (no Emukit required)."""

from __future__ import annotations

import numpy as np

from gpc.emukit import GPcModelWrapper


def _toy_xy(n: int = 5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n, 1))
    Y = np.sin(3.0 * X) + 0.05 * rng.normal(size=(n, 1))
    return X, Y


def test_from_regression_predict_shapes() -> None:
    X, Y = _toy_xy()
    w = GPcModelWrapper.from_regression(X, Y, optimize_iters=5)
    mu, var = w.predict(np.linspace(-1, 1, 7)[:, None])
    assert mu.shape == (7, 1)
    assert var.shape == (7, 1)
    assert np.all(var > 0.0)
    np.testing.assert_allclose(w.X, X)
    np.testing.assert_allclose(w.Y, Y)


def test_set_data_grows_training_set() -> None:
    X, Y = _toy_xy(n=4)
    w = GPcModelWrapper.from_regression(X, Y, optimize_iters=3)
    X2 = np.vstack([X, [[0.25]]])
    Y2 = np.vstack([Y, [[0.1]]])
    w.set_data(X2, Y2)
    assert w.X.shape == (5, 1)
    assert w.Y.shape == (5, 1)
    mu, var = w.predict(np.array([[0.0]]))
    assert mu.shape == (1, 1)
    assert var.shape == (1, 1)


def test_optimize_runs() -> None:
    X, Y = _toy_xy()
    w = GPcModelWrapper.from_regression(X, Y, optimize_iters=5)
    before = w.model.objective()
    w.optimize()
    after = w.model.objective()
    assert np.isfinite(before) and np.isfinite(after)


def test_sparse_wrapper_smoke() -> None:
    X, Y = _toy_xy(n=8)
    Z = np.linspace(-1, 1, 3)[:, None]
    w = GPcModelWrapper.from_sparse_regression(X, Y, Z, optimize_iters=3)
    mu, var = w.predict(np.array([[0.0], [0.5]]))
    assert mu.shape == (2, 1)
    assert var.shape == (2, 1)
    X2 = np.vstack([X, [[0.1]]])
    Y2 = np.vstack([Y, [[0.0]]])
    w.set_data(X2, Y2)
    assert w.X.shape[0] == 9


def test_get_prediction_gradients_finite() -> None:
    X, Y = _toy_xy()
    w = GPcModelWrapper.from_regression(X, Y, optimize_iters=2)
    dmu, dvar = w.get_prediction_gradients(np.array([[0.0], [0.3]]))
    assert dmu.shape == (2, 1)
    assert dvar.shape == (2, 1)
    assert np.all(np.isfinite(dmu))
    assert np.all(np.isfinite(dvar))


def test_import_emukit_module_without_emukit() -> None:
    # The adapter must import even when Emukit is absent.
    import gpc.emukit as em

    assert hasattr(em, "GPcModelWrapper")
