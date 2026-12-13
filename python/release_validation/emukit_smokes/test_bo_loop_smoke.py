"""CIP-0061 / REQ-0026: Emukit-style BO loop with ``gpc`` as surrogate.

Skipped cleanly when Emukit is not installed. Not part of the hard wheel gate.
"""

from __future__ import annotations

import numpy as np
import pytest

emukit = pytest.importorskip("emukit")

from emukit.bayesian_optimization.acquisitions import ExpectedImprovement  # noqa: E402
from emukit.core import ContinuousParameter, ParameterSpace  # noqa: E402
from emukit.core.loop import UserFunctionWrapper  # noqa: E402

from gpc.emukit import GPcModelWrapper  # noqa: E402


def _forrester(x: np.ndarray) -> np.ndarray:
    """Standard 1-D Forrester toy (minimisation)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    return ((6.0 * x - 2.0) ** 2) * np.sin(12.0 * x - 4.0)


@pytest.mark.emukit
def test_expected_improvement_grid_suggest_observe_update() -> None:
    """Minimal acquisition → suggest → observe → update recipe (no Emukit loop)."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 1.0, size=(4, 1))
    Y = _forrester(X)
    model = GPcModelWrapper.from_regression(X, Y, optimize_iters=15)
    model.optimize()

    ei = ExpectedImprovement(model)
    grid = np.linspace(0.0, 1.0, 51)[:, None]
    values = ei.evaluate(grid)
    assert values.shape[0] == grid.shape[0]
    assert np.all(np.isfinite(values))

    x_next = grid[int(np.argmax(values))]
    y_next = _forrester(x_next)
    X_new = np.vstack([model.X, x_next.reshape(1, 1)])
    Y_new = np.vstack([model.Y, y_next.reshape(1, 1)])
    model.set_data(X_new, Y_new)
    model.optimize()
    assert model.X.shape[0] == 5
    mu, var = model.predict(np.array([[0.75]]))
    assert mu.shape == (1, 1)
    assert var.shape == (1, 1)


@pytest.mark.emukit
def test_bayesian_optimization_loop_one_iteration() -> None:
    """One Emukit BayesianOptimizationLoop step (gradient-free acquisition opt)."""
    from emukit.bayesian_optimization.loops import BayesianOptimizationLoop
    from emukit.core.optimization import RandomSearchAcquisitionOptimizer

    rng = np.random.default_rng(1)
    X = rng.uniform(0.0, 1.0, size=(5, 1))
    Y = _forrester(X)
    model = GPcModelWrapper.from_regression(X, Y, optimize_iters=10)
    model.optimize()

    space = ParameterSpace([ContinuousParameter("x", 0.0, 1.0)])
    acquisition = ExpectedImprovement(model)
    # Wrapper is duck-typed IModel (not IDifferentiable), so use random search.
    optimizer = RandomSearchAcquisitionOptimizer(space, num_eval_points=40)
    loop = BayesianOptimizationLoop(
        space=space,
        model=model,
        acquisition=acquisition,
        acquisition_optimizer=optimizer,
    )
    n0 = model.X.shape[0]
    loop.run_loop(UserFunctionWrapper(_forrester), 1)
    assert model.X.shape[0] == n0 + 1
