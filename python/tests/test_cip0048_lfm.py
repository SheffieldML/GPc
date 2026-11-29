"""CIP-0048 Phase 3 & 4: Python façade descriptors and worked SIM / LFM examples."""

import numpy as np
import pytest

import gpc


def test_sim_and_lfm_descriptors():
    k_sim = gpc.kern.Sim(
        output_dim=2, rank=1, lengthscale=[1.1], decay=[0.5, 1.2], W=[[0.8], [-0.4]], delay=[0.2, 0.0]
    )
    assert gpc.kern.EQ_ODE1 is gpc.kern.Sim
    parts = k_sim.to_parts()
    assert len(parts) == 1
    assert parts[0]["type"] == "sim"
    assert parts[0]["output_dim"] == 2
    assert parts[0]["rank"] == 1
    assert parts[0]["delay"] == [0.2, 0.0]

    k_lfm = gpc.kern.Lfm(
        output_dim=2, rank=1, lengthscale=[1.0], C=[0.6, 2.0], B=[2.0, 1.0], W=[[0.9], [0.5]]
    )
    assert gpc.kern.EQ_ODE2 is gpc.kern.Lfm
    parts = k_lfm.to_parts()
    assert len(parts) == 1
    assert parts[0]["type"] == "lfm"
    assert parts[0]["C"] == [0.6, 2.0]
    assert parts[0]["B"] == [2.0, 1.0]

    with pytest.raises(ValueError):
        gpc.kern.Sim(input_dim=1, output_dim=2)
    with pytest.raises(ValueError):
        gpc.kern.Lfm(input_dim=3, output_dim=2)


def test_sim_worked_example():
    """Two-output, one-force SIM regression + latent force inference."""
    t = np.linspace(0.2, 4.0, 12)
    X0 = np.column_stack([t, np.zeros_like(t)])
    X1 = np.column_stack([t, np.ones_like(t)])
    X = np.vstack([X0, X1])

    # Synthetic responses to a smooth pulse u(s) = sin(s)
    y0 = 0.8 * np.sin(t) * np.exp(-0.2 * t)
    y1 = -0.5 * np.sin(np.maximum(t - 0.3, 0.0)) * np.exp(-0.3 * t)
    Y = np.concatenate([y0, y1])[:, None]

    k = gpc.kern.Sim(
        output_dim=2, rank=1, lengthscale=[1.0], decay=[0.6, 0.8], W=[[0.8], [-0.5]], delay=[0.0, 0.3]
    )
    m = gpc.GPRegression(X, Y, kernel=k)
    obj_before = float(m.objective())
    assert np.isfinite(obj_before)

    # Predict at observed outputs and at latent force (index = output_dim = 2)
    X_lat = np.column_stack([t, np.full_like(t, 2.0)])
    mu_out, var_out = m.predict(X)
    mu_lat, var_lat = m.predict(X_lat)
    assert mu_out.shape == (len(X), 1)
    assert mu_lat.shape == (len(X_lat), 1)
    assert np.all(np.isfinite(mu_out)) and np.all(var_out >= 0.0)
    assert np.all(np.isfinite(mu_lat)) and np.all(var_lat >= 0.0)

    m.optimize(iters=15)
    assert float(m.objective()) <= obj_before + 1e-6


def test_lfm_worked_example():
    """Two-output, one-force LFM regression (underdamped + critically damped)."""
    t = np.linspace(0.2, 4.0, 12)
    X0 = np.column_stack([t, np.zeros_like(t)])
    X1 = np.column_stack([t, np.ones_like(t)])
    X = np.vstack([X0, X1])

    y0 = 0.6 * np.sin(1.2 * t) * np.exp(-0.3 * t)
    y1 = 0.4 * t * np.exp(-1.0 * t)
    Y = np.concatenate([y0, y1])[:, None]

    k = gpc.kern.Lfm(
        output_dim=2, rank=1, lengthscale=[1.0], C=[0.6, 2.0], B=[2.0, 1.0], W=[[0.8], [0.5]]
    )
    m = gpc.GPRegression(X, Y, kernel=k)
    obj_before = float(m.objective())
    assert np.isfinite(obj_before)

    X_lat = np.column_stack([t, np.full_like(t, 2.0)])
    mu_lat, var_lat = m.predict(X_lat)
    assert mu_lat.shape == (len(X_lat), 1)
    assert np.all(np.isfinite(mu_lat)) and np.all(var_lat >= 0.0)

    m.optimize(iters=15)
    assert float(m.objective()) <= obj_before + 1e-6
