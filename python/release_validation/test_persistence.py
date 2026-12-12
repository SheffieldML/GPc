"""CIP-0060: core interchange round-trips for release gate."""

from __future__ import annotations

import copy

import numpy as np
import pytest

pytestmark = pytest.mark.release

X = [[-2.0], [-1.0], [0.0], [1.0], [2.5]]
Y = [[0.3], [-0.4], [0.1], [0.8], [0.2]]

FTC = {
    "schema_version": "0.1",
    "type": "models.gp_regression",
    "input_dim": 1,
    "output_dim": 1,
    "approximation": "ftc",
    "kernel": {
        "type": "kern.add",
        "parts": [
            {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0, "ARD": False},
            {"type": "kern.white", "variance": 0.1},
        ],
    },
    "likelihood": {"type": "likelihoods.gaussian", "variance": 0.1},
    "data": {"X": X, "Y": Y},
}


def test_ftc_wire_roundtrip_objective_finite():
    from gpc import interchange as I

    m = I.from_wire(FTC)
    assert np.isfinite(m.objective())
    back = I.to_wire(m, FTC)
    m2 = I.from_wire(back)
    assert m2.objective() == pytest.approx(m.objective(), rel=0, abs=1e-9)


def test_sparse_dtcvar_wire_lengthscale_roundtrip():
    from gpc import interchange as I

    doc = {
        "schema_version": "0.1",
        "type": "models.sparse_gp_regression",
        "input_dim": 2,
        "output_dim": 1,
        "approximation": "dtcvar",
        "sparse_linalg": "lq",
        "inducing_inputs": [[0.0, 0.0], [1.0, 0.5]],
        "kernel": {
            "type": "kern.rbf",
            "variance": 2.0,
            "lengthscale": [0.8, 1.5],
            "ARD": True,
        },
        "likelihood": {"type": "likelihoods.gaussian", "variance": 0.05},
        "data": {
            "X": [[-1.5, 0.2], [0.1, -0.3], [1.4, 1.1]],
            "Y": [[0.1], [0.3], [0.4]],
        },
    }
    back = I.to_wire(I.from_wire(doc), doc)
    assert back["kernel"]["lengthscale"] == pytest.approx([0.8, 1.5], rel=1e-12)


def test_interchange_refuses_unknown_kernel():
    from gpc import interchange as I

    d = copy.deepcopy(FTC)
    d["kernel"]["parts"][0]["type"] = "kern.nonesuch"
    with pytest.raises(I.InterchangeError):
        I.from_wire(d)
