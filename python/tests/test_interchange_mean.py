"""CIP-0042 Phase 6: mean functions in the interchange format (schema 0.1 extension)."""
import copy

import numpy as np
import pytest

import gpc
from gpc import interchange as I
from gpc import mappings

X = [[-2.0], [-1.0], [0.0], [1.0], [2.5]]
Y = [[0.3], [-0.4], [0.1], [0.8], [0.2]]

NESTED = {"type": "mean.additive", "parts": [
    {"type": "mean.linear", "input_dim": 1, "output_dim": 1, "weights": [[0.5]]},
    {"type": "mean.constant", "input_dim": 1, "output_dim": 1, "value": -0.2}]}

DOC = {
    "schema_version": "0.1", "type": "models.gp_regression",
    "input_dim": 1, "output_dim": 1, "approximation": "ftc",
    "kernel": {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0, "ARD": False},
    "likelihood": {"type": "likelihoods.gaussian", "variance": 0.1},
    "mean": NESTED,
    "data": {"X": X, "Y": Y},
}


def _oracle(a, c, noise=0.1):
    x, y = np.array(X), np.array(Y) - (a * np.array(X) + c)
    K = np.exp(-0.5 * (x - x.T) ** 2) + noise * np.eye(5)
    return (-0.5 * y.T @ np.linalg.solve(K, y)
            - 0.5 * np.linalg.slogdet(K)[1] - 2.5 * np.log(2 * np.pi)).item()


def test_nested_additive_mean_matches_numpy_oracle():
    m = I.from_wire(DOC)
    assert -m.objective() == pytest.approx(_oracle(0.5, -0.2), abs=1e-9)
    Xn = np.array([[0.7], [3.0]])
    mu, _ = m.predict(Xn)
    plain = I.from_wire({**DOC, "mean": {"type": "mean.constant", "value": 0.0}})
    mu0, _ = plain.predict(Xn)
    # Same data, so mean prediction differs by the shifted data; check the formula instead.
    x, y = np.array(X), np.array(Y) - (0.5 * np.array(X) - 0.2)
    K = np.exp(-0.5 * (x - x.T) ** 2) + 0.1 * np.eye(5)
    Ks = np.exp(-0.5 * (Xn - x.T) ** 2)
    expect = Ks @ np.linalg.solve(K, y) + (0.5 * Xn - 0.2)
    assert np.allclose(mu.ravel(), expect.ravel(), atol=1e-9)


def test_round_trip_keeps_structure_and_reads_back_parameters():
    m = I.from_wire(DOC)
    paths = [p for p in m.param_paths() if p.startswith("mean_function.")]
    assert len(paths) == 2
    lin = [p for p in paths if "linmap" in p][0]
    m.set_by_path(lin, 0.9)
    back = I.to_wire(m)
    assert back["mean"]["type"] == "mean.additive"
    assert back["mean"]["parts"][0]["weights"][0][0] == pytest.approx(0.9)
    assert back["mean"]["parts"][1]["value"] == pytest.approx(-0.2)
    again = I.from_wire(back)
    assert again.objective() == pytest.approx(m.objective(), abs=1e-10)


def test_agrees_with_python_facade():
    Xn, Yn = np.array(X), np.array(Y)
    mean = mappings.Linear(1, 1, A=[[0.5]]) + mappings.Constant(1, 1, -0.2)
    g = gpc.GPRegression(Xn, Yn, kernel=gpc.kern.RBF(1), mean_function=mean)
    g.set_by_path("likelihood.variance", 0.1)
    assert I.from_wire(DOC).objective() == pytest.approx(g.objective(), abs=1e-9)


def test_compound_and_identity_and_sparse():
    doc = copy.deepcopy(DOC)
    doc["mean"] = {"type": "mean.compound", "parts": [
        {"type": "mean.identity", "input_dim": 1},
        {"type": "mean.linear", "input_dim": 1, "output_dim": 1, "weights": [[0.5]]}]}
    assert -I.from_wire(doc).objective() == pytest.approx(_oracle(0.5, 0.0), abs=1e-9)
    sp = copy.deepcopy(DOC)
    sp.update(type="models.sparse_gp_regression", approximation="dtcvar",
              sparse_linalg="lq", inducing_inputs=X)
    del sp["approximation"]
    sp["approximation"] = "fitc"
    ftc = I.from_wire(DOC)
    s = I.from_wire(sp)
    assert -s.objective() == pytest.approx(-ftc.objective(), abs=1e-4)


@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d["mean"]["parts"][0].update(input_dim=2, weights=[[0.5], [0.1]]), "2 -> 1"),
    (lambda d: d["mean"]["parts"][0].update(output_dim=2, weights=[[0.5, 0.1]]), "1 -> 2"),
    (lambda d: d["mean"]["parts"][1].update(type="mean.nonesuch"), "mean.nonesuch"),
    (lambda d: d.update(normalizer={"type": "normalizer.center", "mean": 0.1}), "exclusive|cannot both"),
    (lambda d: d["mean"]["parts"][0].update(weights=[[0.5, 0.2]]), "weights"),
])
def test_bad_mean_documents_are_refused_with_the_field_named(mutate, needle):
    bad = copy.deepcopy(DOC)
    mutate(bad)
    with pytest.raises(I.InterchangeError, match=needle):
        I.from_wire(bad)


def test_legacy_constant_bias_form_still_works():
    doc = copy.deepcopy(DOC)
    doc["mean"] = {"type": "mean.constant", "value": 0.3}
    assert -I.from_wire(doc).objective() == pytest.approx(_oracle(0.0, 0.3), abs=1e-9)
