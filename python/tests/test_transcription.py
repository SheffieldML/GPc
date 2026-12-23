"""CIP-0063 Phase 4: TranscriptionRegulation Python surface."""

from __future__ import annotations

import numpy as np
import pytest

import gpc


def _synthetic_course(p: int = 21, j: int = 1):
    t_grid = np.linspace(0.0, 2.0, p)
    t_obs = t_grid[::2]
    rng = np.random.default_rng(0)
    Y = 0.4 + 0.2 * np.sin(2 * np.pi * t_obs / 2.0)
    Y = np.column_stack([Y + 0.05 * rng.normal(size=t_obs.shape[0]) for _ in range(j)])
    return t_obs, Y


def test_construct_and_log_lik():
    t_obs, Y = _synthetic_course()
    m = gpc.models.TranscriptionRegulation(
        t_obs, Y, grid_points=21, responses="linear", link="identity"
    )
    assert m.num_genes == 1
    assert m.num_obs == t_obs.shape[0]
    assert m.grid_points == 21
    f = np.zeros(m.grid_points)
    ll = m.log_lik(f)
    assert np.isfinite(ll)


def test_elliptical_slice_fixed_psi():
    t_obs, Y = _synthetic_course()
    m = gpc.models.TranscriptionRegulation(
        t_obs, Y, grid_points=21, responses="linear", link="identity"
    )
    m.set_kinetics(0, B=0.1, D=1.0, A=0.0, sigma=0.2)
    res = gpc.inference.elliptical_slice(m, num_samples=20, burn_in=5, thin=1, seed=2)
    assert res.samples.shape == (20, 21)
    assert res.log_likelihood.shape == (20,)


def test_transcription_mcmc_rw_smoke():
    t_obs, Y = _synthetic_course()
    m = gpc.models.TranscriptionRegulation(
        t_obs, Y, grid_points=21, responses="linear", link="identity"
    )
    m.set_kinetics(0, B=0.15, D=1.0, A=0.0, sigma=0.15)
    res = gpc.inference.transcription_mcmc(
        m, num_samples=30, burn_in=20, thin=1, seed=4, kinetic="rw"
    )
    assert res.f.shape[0] == 30
    assert res.a.shape == res.f.shape
    assert res.kinetics.shape[0] == 30
    assert len(res.kinetic_names) == res.kinetics.shape[1]
    assert 0.0 <= res.latent_accept_rate <= 1.0


def test_control_variables_dispatches_to_mcmc():
    t_obs, Y = _synthetic_course()
    m = gpc.models.TranscriptionRegulation(
        t_obs, Y, grid_points=21, responses="linear", link="identity"
    )
    m.set_kinetics(0, B=0.1, D=0.9, A=0.0, sigma=0.2)
    res = gpc.inference.control_variables(m, num_samples=15, burn_in=10, seed=5)
    assert isinstance(res, gpc.inference.TranscriptionMcmcResult)
    assert res.f.shape[0] == 15


def test_exp_activation_construct():
    t_obs, Y = _synthetic_course()
    m = gpc.models.TranscriptionRegulation(
        t_obs, Y, grid_points=21, responses="activation", link="exp"
    )
    m.set_kinetics(0, B=0.08, D=1.0, gamma=0.7, sigma=0.2)
    f = 0.1 * np.sin(np.linspace(0, 2 * np.pi, m.grid_points))
    assert np.isfinite(m.log_lik(f))


@pytest.mark.parametrize("responses,link", [("activation", "exp"), ("linear", "identity")])
def test_multi_gene_default_priors_give_proper_posterior(responses, link):
    t_obs, Y = _synthetic_course(j=3)
    m = gpc.models.TranscriptionRegulation(
        t_obs, Y, grid_points=21, responses=responses, link=link, pin_reference_gene=1
    )
    for j in range(m.num_genes):
        m.set_kinetics(j, B=0.1, D=1.0, sigma=0.2)
    res = gpc.inference.transcription_mcmc(
        m, num_samples=10, burn_in=5, thin=1, seed=3, kinetic="rw"
    )
    assert res.f.shape[0] == 10
    assert np.all(np.isfinite(res.kinetics))


def test_multi_gene_without_default_priors_is_refused():
    t_obs, Y = _synthetic_course(j=3)
    m = gpc.models.TranscriptionRegulation(
        t_obs, Y, grid_points=21, responses="activation", link="exp",
        pin_reference_gene=1, add_default_priors=False,
    )
    with pytest.raises(gpc.GpcError, match="sensitivity"):
        gpc.inference.transcription_mcmc(m, num_samples=5, burn_in=2, seed=3, kinetic="rw")
