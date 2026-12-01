"""CIP-0050: Path-based parameter tying and sharing tests."""

import numpy as np
import pytest

import gpc


def test_tie_compound_kernel_optimisation():
    rng = np.random.default_rng(42)
    X = np.linspace(0, 4, 25)[:, None]
    Y = np.sin(X) + 0.1 * rng.standard_normal((25, 1))

    k = gpc.kern.RBF(1, variance=1.0, lengthscale=0.8) + gpc.kern.RBF(
        1, variance=0.5, lengthscale=2.0
    )
    m = gpc.models.GPRegression(X, Y, kernel=k)

    # Tie the two RBF lengthscales together.
    m.tie("rbf.lengthscale", "rbf_1.lengthscale")
    assert len(m.ties()) == 1
    assert list(m.ties()[0]) == ["rbf.lengthscale", "rbf_1.lengthscale"]
    assert np.isclose(m.get_by_path("rbf.lengthscale"), m.get_by_path("rbf_1.lengthscale"))

    # Optimise: tied lengthscales must remain identical and objective must decrease.
    obj0 = m.objective()
    m.optimize(iters=40)
    assert m.objective() <= obj0 + 1e-6
    assert np.isclose(
        m.get_by_path("rbf.lengthscale"), m.get_by_path("rbf_1.lengthscale"), rtol=1e-12
    )

    # Untie and verify tie list is empty.
    m.untie("rbf_1.lengthscale")
    assert len(m.ties()) == 0


def test_tie_refuses_invalid_and_incompatible_transforms():
    X = np.linspace(0, 2, 10)[:, None]
    Y = np.sin(X)
    k = gpc.kern.RBF(1) + gpc.kern.RBF(1)
    m = gpc.models.GPRegression(X, Y, kernel=k)

    # Fewer than two paths is refused.
    with pytest.raises(Exception):
        m.tie("rbf.lengthscale")

    # Incompatible transforms (bounded vs default positive) cannot be tied.
    m.constrain_bounded("rbf.variance", 0.1, 2.0)
    with pytest.raises(Exception):
        m.tie("rbf.variance", "rbf_1.variance")
