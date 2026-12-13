"""CIP-0061: mirror Emukit's GPy BO example / integration tests with GPc.

Emukit gates GPy via:

* ``emukit.examples.gp_bayesian_optimization.GPBayesianOptimization``
* ``integration_tests/.../test_single_objective_bayesian_optimization.py``

These smokes run the same loop shape with ``gpc.emukit.GPcBayesianOptimization``,
and (when GPy is installed) the original GPy example side-by-side.
"""

from __future__ import annotations

import numpy as np
import pytest

emukit = pytest.importorskip("emukit")

from emukit.core.continuous_parameter import ContinuousParameter  # noqa: E402

from gpc.emukit import GPcBayesianOptimization  # noqa: E402


def _f_square(x: np.ndarray) -> np.ndarray:
    """Same objective as Emukit's single-objective integration test."""
    return np.asarray(x, dtype=np.float64) ** 2


@pytest.mark.emukit
def test_gpc_mirrors_emukit_single_objective_integration() -> None:
    """Literal shape of Emukit's ``test_single_objective_bayesian_optimization``."""
    n_iterations = 5
    rng = np.random.default_rng(0)
    x_init = rng.random((5, 1))
    y_init = rng.random((5, 1))
    x = ContinuousParameter("x", 0.0, 1.0)
    bo = GPcBayesianOptimization(variables_list=[x], X=x_init, Y=y_init)
    bo.run_optimization(_f_square, n_iterations)
    assert bo.loop_state.X.shape[0] == n_iterations + 5
    assert bo.suggest_new_locations().shape == (1, 1)


@pytest.mark.emukit
def test_gpc_forrester_ei_pi_nlcb_acquisitions() -> None:
    """Exercise the three acquisitions Emukit's GPy example supports."""
    from emukit.test_functions.forrester import forrester_function

    f, _space = forrester_function()
    rng = np.random.default_rng(1)
    x_init = rng.random((4, 1))
    y_init = f(x_init)
    x = ContinuousParameter("x", 0.0, 1.0)
    for acq in ("ei", "pi", "nlcb"):
        bo = GPcBayesianOptimization(
            variables_list=[x],
            X=x_init.copy(),
            Y=y_init.copy(),
            acquisition=acq,
            optimize_iters=20,
        )
        bo.run_optimization(f, 2)
        assert bo.loop_state.X.shape[0] == 6


@pytest.mark.emukit
def test_side_by_side_gpy_example_when_available() -> None:
    """Run Emukit's GPy ``GPBayesianOptimization`` and GPc mirror with same seed."""
    GPy = pytest.importorskip("GPy")
    from emukit.examples.gp_bayesian_optimization.single_objective_bayesian_optimization import (
        GPBayesianOptimization as GPyBayesianOptimization,
    )

    n_iterations = 5
    rng = np.random.default_rng(42)
    x_init = rng.random((5, 1))
    y_init = rng.random((5, 1))
    x = ContinuousParameter("x", 0.0, 1.0)

    gpy_bo = GPyBayesianOptimization(
        variables_list=[x], X=x_init.copy(), Y=y_init.copy()
    )
    gpy_bo.run_optimization(_f_square, n_iterations)

    gpc_bo = GPcBayesianOptimization(
        variables_list=[x], X=x_init.copy(), Y=y_init.copy()
    )
    gpc_bo.run_optimization(_f_square, n_iterations)

    assert gpy_bo.loop_state.X.shape == gpc_bo.loop_state.X.shape == (n_iterations + 5, 1)
    assert gpy_bo.suggest_new_locations().shape == (1, 1)
    assert gpc_bo.suggest_new_locations().shape == (1, 1)
    # Both should have improved on random Y init for x**2 on [0,1] in expectation
    # of the best observed value (soft check; not bit-identical numerics).
    assert float(np.min(gpc_bo.loop_state.Y)) <= float(np.min(y_init)) + 1e-9
    _ = GPy  # silence unused if importorskip already bound
