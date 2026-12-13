"""CIP-0016: gpc.interchange against a numpy oracle (no gp-scuderia needed)."""
import copy

import numpy as np
import pytest

from gpc import interchange as I

X = [[-2.0], [-1.0], [0.0], [1.0], [2.5]]
Y = [[0.3], [-0.4], [0.1], [0.8], [0.2]]

FTC = {
    "schema_version": "0.1", "type": "models.gp_regression",
    "input_dim": 1, "output_dim": 1, "approximation": "ftc",
    "kernel": {"type": "kern.add", "parts": [
        {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0, "ARD": False},
        {"type": "kern.white", "variance": 0.1}]},
    "likelihood": {"type": "likelihoods.gaussian", "variance": 0.1},
    "data": {"X": X, "Y": Y},
}


def _ftc_oracle(noise_total):
    x, y = np.array(X), np.array(Y)
    K = np.exp(-0.5 * (x - x.T) ** 2) + noise_total * np.eye(5)
    return (-0.5 * y.T @ np.linalg.solve(K, y)
            - 0.5 * np.linalg.slogdet(K)[1] - 2.5 * np.log(2 * np.pi)).item()


def test_ftc_white_and_likelihood_both_add():
    m = I.from_wire(FTC)
    assert -m.objective() == pytest.approx(_ftc_oracle(0.2), abs=1e-9)


def test_default_noise_ownership_unchanged_without_opt_in():
    m = I.from_wire(FTC)
    m.set_allow_white_and_noise(False)
    assert -m.objective() == pytest.approx(_ftc_oracle(0.1), abs=1e-9)


def test_ard_round_trip_is_exact():
    doc = {
        "schema_version": "0.1", "type": "models.sparse_gp_regression",
        "input_dim": 2, "output_dim": 1, "approximation": "dtcvar",
        "sparse_linalg": "lq", "inducing_inputs": [[0.0, 0.0], [1.0, 0.5]],
        "kernel": {"type": "kern.rbf", "variance": 2.0,
                   "lengthscale": [0.8, 1.5], "ARD": True},
        "likelihood": {"type": "likelihoods.gaussian", "variance": 0.05},
        "data": {"X": [[-1.5, 0.2], [0.1, -0.3], [1.4, 1.1]],
                 "Y": [[0.1], [0.3], [0.4]]},
    }
    back = I.to_wire(I.from_wire(doc), doc)
    assert back["kernel"]["lengthscale"] == pytest.approx([0.8, 1.5], rel=1e-12)
    assert back["likelihood"]["variance"] == pytest.approx(0.05, rel=1e-12)


def test_omitted_sparse_linalg_defaults_to_stable():
    """CIP-0056: wire omit → StableFactor; to_json writes the resolved mode."""
    doc = {
        "schema_version": "0.1", "type": "models.sparse_gp_regression",
        "input_dim": 1, "output_dim": 1, "approximation": "dtcvar",
        "inducing_inputs": [[0.0], [1.0]],
        "kernel": {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0},
        "likelihood": {"type": "likelihoods.gaussian", "variance": 0.1},
        "data": {"X": [[-1.0], [0.0], [1.0], [2.0]],
                 "Y": [[0.1], [0.2], [0.0], [-0.1]]},
    }
    assert "sparse_linalg" not in doc
    omit = I.from_wire(doc)
    explicit = I.from_wire({**doc, "sparse_linalg": "stable"})
    assert -omit.objective() == pytest.approx(-explicit.objective(), rel=1e-12)
    assert I.to_wire(omit)["sparse_linalg"] == "stable"


@pytest.mark.parametrize("mutate", [
    lambda d: d["kernel"]["parts"][0].update(type="kern.nonesuch"),
    lambda d: d["data"].update(X=[[0.0, 1.0]] * 5),
    lambda d: d.update(schema_version="9.9"),
    lambda d: d.pop("data"),
])
def test_refuses_rather_than_guesses(mutate):
    d = copy.deepcopy(FTC)
    mutate(d)
    with pytest.raises(I.InterchangeError):
        I.from_wire(d)


# ---------------------------------------------------------------------------
# CIP-0008 deep GP (models.deep_gp, inference: vi)

DX = np.array([[-1.6], [-0.9], [-0.2], [0.4], [1.1], [1.8]])
DY = np.array([[0.4], [-0.3], [0.2], [0.7], [-0.1], [0.5]])
DZ = np.array([[-1.2], [0.0], [1.3]])
DVAR, DLS, DSIG2 = 1.3, 0.8, 0.15


def _rbf(A, B, var=DVAR, ls=DLS):
    d = A[:, None, :] - B[None, :, :]
    return var * np.exp(-0.5 * np.sum(d ** 2, axis=-1) / ls ** 2)


def _one_layer_doc(q_mean, q_cov_chol):
    Z = DZ
    return {
        "schema_version": "0.1", "type": "models.deep_gp",
        "input_dim": 1, "output_dim": 1, "inference": "vi",
        "layers": [{
            "kernel": {"type": "kern.rbf", "variance": DVAR,
                       "lengthscale": DLS, "ARD": False},
            "inducing": {"family": "points", "z": Z.tolist()},
            "mean_map": {"type": "mean.linear", "weight": [[0.0]]},
            "variational": {"family": "variational.gaussian", "whiten": True,
                            "q_mean": q_mean.tolist(),
                            "q_chol": [q_cov_chol.tolist()]},
            "output_dim": 1,
        }],
        "likelihood": {"type": "likelihoods.gaussian", "variance": DSIG2},
        "monte_carlo": {"num_samples": 1, "seed": 0},
        "data": {"X": DX.tolist(), "Y": DY.tolist()},
    }


def _optimal_whitened_q():
    """q(v) with v = Lu^{-1} u at the collapsed optimum (Titsias 2009)."""
    Kuu = _rbf(DZ, DZ) + 1e-10 * np.eye(len(DZ))
    Lu = np.linalg.cholesky(Kuu)
    A = np.linalg.solve(Lu, _rbf(DZ, DX))
    beta = 1.0 / DSIG2
    S = np.linalg.inv(np.eye(len(DZ)) + beta * A @ A.T)
    m = beta * S @ A @ DY
    return m, np.linalg.cholesky(S), Lu, A


def _collapsed_bound():
    Kuu = _rbf(DZ, DZ) + 1e-10 * np.eye(len(DZ))
    Kfu = _rbf(DX, DZ)
    Qff = Kfu @ np.linalg.solve(Kuu, Kfu.T)
    Kff_diag = np.full(len(DX), DVAR)
    C = Qff + DSIG2 * np.eye(len(DX))
    logN = (-0.5 * DY.T @ np.linalg.solve(C, DY)
            - 0.5 * np.linalg.slogdet(C)[1] - 0.5 * len(DX) * np.log(2 * np.pi))
    trace_term = (np.sum(Kff_diag) - np.trace(Qff)) / (2 * DSIG2)
    return (logN - trace_term).item()


def test_deep_one_layer_matches_collapsed_bound():
    m_v, L_v, _, _ = _optimal_whitened_q()
    m = I.from_wire(_one_layer_doc(m_v, L_v))
    assert -m.objective() == pytest.approx(_collapsed_bound(), abs=1e-6)


def test_deep_one_layer_predictive_matches_sparse_whitened():
    m_v, L_v, Lu, A = _optimal_whitened_q()
    m = I.from_wire(_one_layer_doc(m_v, L_v))
    Xs = np.array([[-1.0], [0.3], [2.0]])
    mean, var = m.predict(Xs)
    As = np.linalg.solve(Lu, _rbf(DZ, Xs))
    S = L_v @ L_v.T
    want_mean = (As.T @ m_v).ravel()
    want_var = (_rbf(Xs, Xs).diagonal() - np.sum(As ** 2, axis=0)
                + np.sum(As * (S @ As), axis=0) + DSIG2)
    np.testing.assert_allclose(mean.ravel(), want_mean, atol=1e-6)
    np.testing.assert_allclose(var.ravel(), want_var, atol=1e-6)


def _two_layer_doc():
    q_chol = [[[1.0, 0.0, 0.0], [0.2, 0.9, 0.0], [-0.1, 0.3, 0.8]]]
    return {
        "schema_version": "0.1", "type": "models.deep_gp",
        "input_dim": 2, "output_dim": 1, "inference": "vi",
        "layers": [
            {"kernel": {"type": "kern.rbf", "variance": 1.0,
                        "lengthscale": 1.0, "ARD": False},
             "inducing": {"family": "points",
                          "z": [[-1.0, 0.0], [0.0, 0.5], [1.0, -0.5]]},
             "mean_map": {"type": "mean.linear", "weight": [[1.0, 0.0], [0.0, 1.0]]},
             "variational": {"family": "variational.gaussian", "whiten": True,
                             "q_mean": [[0.1, 0.0], [0.0, 0.1], [-0.1, 0.2]],
                             "q_chol": q_chol * 2},
             "output_dim": 2},
            {"kernel": {"type": "kern.rbf", "variance": 1.0,
                        "lengthscale": 1.0, "ARD": False},
             "inducing": {"family": "points",
                          "z": [[-1.0, 0.0], [0.0, 0.5], [1.0, -0.5]]},
             "mean_map": {"type": "mean.linear", "weight": [[0.0], [0.0]]},
             "variational": {"family": "variational.gaussian", "whiten": True,
                             "q_mean": [[0.0], [0.1], [0.0]],
                             "q_chol": [[[1.0, 0.0, 0.0], [0.2, 0.9, 0.0], [-0.1, 0.3, 0.8]]]},
             "output_dim": 1},
        ],
        "likelihood": {"type": "likelihoods.gaussian", "variance": 0.1},
        "monte_carlo": {"num_samples": 10, "seed": 3},
        "data": {"X": [[-1.0, 0.2], [0.1, -0.3], [0.7, 0.9], [-0.4, -0.8], [1.2, 0.1]],
                 "Y": [[0.1], [0.3], [0.4], [-0.2], [0.0]]},
    }


def test_deep_two_layer_elbo_is_repeatable_and_predicts():
    m = I.from_wire(_two_layer_doc())
    e1 = m.objective()
    assert np.isfinite(e1)
    assert m.objective() == pytest.approx(e1, abs=1e-12)
    mean, var = m.predict(np.array([[0.0, 0.0], [1.0, -1.0]]))
    assert mean.shape == (2,) and var.shape == (2,)  # same 1-D layout as the GP model
    assert np.all(np.isfinite(mean)) and np.all(var > 0)
    assert m.is_laplace() is False


def _deep_mut(mutate):
    d = copy.deepcopy(_two_layer_doc())
    mutate(d)
    return d


def _add_nonsquare_hidden_layer(d):
    """Replace layer 1 with a hidden layer 2 -> 3 and append a final 3 -> 1 layer."""
    d["layers"][1] = {
        "kernel": {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0, "ARD": False},
        "inducing": {"family": "points", "z": [[-1.0, 0.0], [0.0, 0.5], [1.0, -0.5]]},
        "mean_map": {"type": "mean.linear", "weight": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
        "variational": {"family": "variational.gaussian", "whiten": True,
                        "q_mean": [[0.0, 0.0, 0.0]] * 3,
                        "q_chol": [[[1.0, 0.0, 0.0], [0.2, 0.9, 0.0], [-0.1, 0.3, 0.8]]] * 3},
        "output_dim": 3,
    }
    d["layers"].append({
        "kernel": {"type": "kern.rbf", "variance": 1.0, "lengthscale": 1.0, "ARD": False},
        "inducing": {"family": "points", "z": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
        "mean_map": {"type": "mean.linear", "weight": [[0.0], [0.0], [0.0]]},
        "variational": {"family": "variational.gaussian", "whiten": True,
                        "q_mean": [[0.0], [0.0], [0.0]],
                        "q_chol": [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]},
        "output_dim": 1,
    })


@pytest.mark.parametrize("mutate", [
    # final-layer mean map must be zero: GPc applies no final-layer mean
    lambda d: d["layers"][1]["mean_map"].update(weight=[[0.5], [0.0]]),
    # whitened q only
    lambda d: d["layers"][0]["variational"].update(whiten=False),
    # Gaussian likelihood only
    lambda d: d["likelihood"].update(type="likelihoods.bernoulli"),
    # no white kernels in deep layers
    lambda d: d["layers"][0].update(kernel={"type": "kern.white", "variance": 0.1}),
    # hidden layers must be square after the first
    lambda d: _add_nonsquare_hidden_layer(d),
])
def test_deep_refuses_what_it_cannot_realise(mutate):
    with pytest.raises(I.InterchangeError):
        I.from_wire(_deep_mut(mutate))


def test_deep_kernel_params_survive_construction():
    # The CDeepGp constructor resets hidden-layer variances to chi/(L-1) = 1.0;
    # the reader must restore the document's values. Use non-default values.
    d = _two_layer_doc()
    d["layers"][0]["kernel"]["variance"] = 1.7
    d["layers"][1]["kernel"].update(variance=2.0, lengthscale=0.6)
    m = I.from_wire(d)
    assert sorted(m.kernel_params(0)) == pytest.approx(sorted([1.7, 1.0]), rel=1e-12)
    # GPc stores the RBF scale as 1/lengthscale^2 (the one-layer oracle test relies on it).
    assert sorted(m.kernel_params(1)) == pytest.approx(sorted([2.0, 1.0 / 0.6 ** 2]), rel=1e-12)


def test_deep_frozen_eps_fixes_the_monte_carlo_draw():
    import gpc

    # Training draws one eps per (point, sample, hidden unit): N * S * hidden width.
    n_eps = 5 * 10 * 2
    m = I.from_wire(_two_layer_doc())
    m.set_frozen_eps(np.zeros((n_eps, 1)))
    e_zero = m.objective()
    assert m.objective() == pytest.approx(e_zero, abs=1e-12)
    m.set_frozen_eps(np.ones((n_eps, 1)))
    assert abs(m.objective() - e_zero) > 1e-8
    m.set_frozen_eps(np.zeros((3, 1)))
    with pytest.raises(gpc.GpcError):
        m.objective()
