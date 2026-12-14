"""Posterior sampling and INLA-style hyperparameter integration
(CIP-003B / CIP-0044 / CIP-0053 / CIP-0057 / CIP-0062 / CIP-0063).

Thin façade over the C++ ``CHmc`` sampler, ``CEss`` elliptical slice sampler,
control-variable MH (``CControlVar``), whitened joint HMC
(``CWhitenedJointTarget``), transcription ODE MCMC, and ``CInlaHyperparameters``.
Sampling and INLA run in C++; NumPy arrays cross the boundary once::

    import gpc
    m = gpc.models.GPRegression(X, Y, kernel=gpc.kern.RBF(1))
    for path in ("rbf.lengthscale", "rbf.variance", "likelihood.variance"):
        gpc.inference.set_prior(m, path, "gamma", 2.0, 1.0)
    res = gpc.inference.hmc(m, num_samples=2000, burn_in=300)
    res.to_csv("samples.csv")

    clf = gpc.models.GPClassification(X, Y, inference="laplace")
    gpc.inference.set_prior(clf, "rbf.lengthscale", "gamma", 2.0, 1.0)
    gpc.inference.set_prior(clf, "rbf.variance", "gamma", 2.0, 1.0)
    inla = gpc.inference.inla(clf, Xtest)
    mu, var = inla.mean, inla.variance

    ess = gpc.inference.elliptical_slice(clf, num_samples=500, burn_in=100, seed=1)
    ess.to_csv("latent_samples.csv")

    cvar = gpc.inference.control_variables(clf, num_samples=500, burn_in=100, seed=1)
    cvar.to_csv("control_var_samples.csv")

    joint = gpc.inference.whitened_joint_hmc(clf, num_samples=400, burn_in=100, seed=1)
    joint.to_csv("joint_samples.csv")

Priors sit on the natural (constrained) value of a parameter, as in GPy. Unlike
GPy, the HMC target includes the change-of-variables Jacobian by default
(``include_jacobian=False`` reproduces GPy) and an improper target (a sampled
parameter with no prior) is refused rather than sampled. INLA always includes
the Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

_FAMILIES = {
    "gamma": 2,
    "gaussian": (1, 2),
    "normal": 2,
    "loggaussian": 2,
    "halft": 2,
    "invgamma": 2,
    "inversegamma": 2,
    "uniform": 2,
    "exponential": 1,
    "studentt": 3,
}


def prior_spec(family: Any, *params: float) -> str:
    """Return the ``family:p1,p2`` text spec understood by the C++ core.

    Accepts either a :class:`gpc.priors.Prior` instance or ``(family, *params)``.
    """
    if hasattr(family, "spec") and not isinstance(family, str):
        if params:
            raise ValueError("Do not pass extra parameters when passing a Prior instance")
        if not family.spec:
            raise ValueError(f"{type(family).__name__} cannot be attached as a scalar prior spec")
        return str(family.spec)
    key = str(family).lower()
    if key not in _FAMILIES:
        raise ValueError(
            f"unknown prior family {family!r}; use one of {sorted(_FAMILIES)}"
        )
    expected = _FAMILIES[key]
    if isinstance(expected, tuple):
        if len(params) not in expected:
            raise ValueError(
                f"{key} prior takes {expected} parameter(s), got {len(params)}"
            )
    elif len(params) != expected:
        raise ValueError(
            f"{key} prior takes {expected} parameter(s), got {len(params)}"
        )
    return key + ":" + ",".join(repr(float(p)) for p in params)


def set_prior(model: Any, path: str, family: Any, *params: float) -> None:
    """Attach a prior to the parameter at ``path`` (natural units).

    ``family`` may be a :class:`gpc.priors.Prior` instance (e.g.
    ``gpc.priors.LogGaussian(0, 1)``) or a family name with scalar parameters
    (e.g. ``"gamma", 2.0, 1.0``).
    """
    model.set_prior(path, prior_spec(family, *params))


@dataclass
class HmcResult:
    """Output of :func:`hmc`.

    ``samples`` has one row per draw and one column per sampled parameter, in
    natural (constrained) units; ``names`` labels the columns.
    """

    names: list[str]
    samples: np.ndarray
    log_posterior: np.ndarray
    accept_rate: float
    step_size: float

    def to_csv(self, path: str) -> None:
        """Write ``iteration,log_posterior,<names>`` (same layout as ``gp sample``)."""
        header = ",".join(["iteration", "log_posterior", *self.names])
        rows = np.column_stack(
            [
                np.arange(self.samples.shape[0]),
                self.log_posterior.reshape(-1),
                self.samples,
            ]
        )
        np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.17g")

    def mean(self) -> dict[str, float]:
        """Posterior mean of each parameter."""
        return {n: float(self.samples[:, j].mean()) for j, n in enumerate(self.names)}


@dataclass
class EssResult:
    """Output of :func:`elliptical_slice`.

    ``samples`` is ``(S, N)`` for elementwise likelihoods, or ``(S, N, C)`` for
    multi-class CapPointDerivs blocks (softmax; CIP-005A). Flat CSV export uses
    column-major order over outputs when samples are 3-D
    (``samples[:, i, c]`` → column ``i + N*c``). ``log_likelihood`` is the site
    log-density ``log p(y|f)``, not the marginal likelihood.
    """

    names: list[str]
    samples: np.ndarray
    log_likelihood: np.ndarray

    def _flat_samples(self) -> np.ndarray:
        """``(S, N)`` or ``(S, N*C)`` with column-major flatten over classes."""
        s = np.asarray(self.samples)
        if s.ndim == 2:
            return s
        if s.ndim == 3:
            # (S, N, C) → (S, N*C) with col = i + N*c
            S, N, C = s.shape
            out = np.empty((S, N * C), dtype=s.dtype)
            for c in range(C):
                out[:, c * N : (c + 1) * N] = s[:, :, c]
            return out
        raise ValueError(f"EssResult.samples must be 2-D or 3-D, got shape {s.shape}")

    def to_csv(self, path: str) -> None:
        """Write ``iteration,log_likelihood,<names>``."""
        flat = self._flat_samples()
        header = ",".join(["iteration", "log_likelihood", *self.names])
        rows = np.column_stack(
            [
                np.arange(flat.shape[0]),
                self.log_likelihood.reshape(-1),
                flat,
            ]
        )
        np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.17g")

    def mean(self) -> dict[str, float]:
        """Mean of each named latent across retained draws."""
        flat = self._flat_samples()
        return {n: float(flat[:, j].mean()) for j, n in enumerate(self.names)}


@dataclass
class WhitenedJointResult:
    """Output of :func:`whitened_joint_hmc`.

    ``eta`` is whitened latents (n x N), ``f`` recovers ``mu + U.T @ eta``,
    and ``theta`` holds hyperparameters in natural units (or ``None`` when
    every hyperparameter was fixed). ``names`` concatenates eta, f, and theta
    labels for CSV export.
    """

    names: list[str]
    names_eta: list[str]
    names_f: list[str]
    names_theta: list[str]
    eta: np.ndarray
    f: np.ndarray
    theta: np.ndarray | None
    log_posterior: np.ndarray
    accept_rate: float
    step_size: float

    def to_csv(self, path: str) -> None:
        """Write ``iteration,log_posterior,eta[...],f[...],<theta names>``."""
        header = ",".join(["iteration", "log_posterior", *self.names])
        blocks = [
            np.arange(self.eta.shape[0])[:, None],
            self.log_posterior.reshape(-1, 1),
            self.eta,
            self.f,
        ]
        if self.theta is not None and self.theta.size:
            blocks.append(self.theta)
        rows = np.hstack(blocks)
        np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.17g")


@dataclass
class ControlVarResult:
    """Output of :func:`control_variables` (CIP-0062).

    ``samples`` is ``(S, N)`` for the D=1 first delivery. ``control_inputs`` is
    the frozen ``M × d`` matrix used for the retained draws.
    """

    names: list[str]
    samples: np.ndarray
    log_likelihood: np.ndarray
    control_inputs: np.ndarray
    accept_rate: float
    residual_trace_fraction: float

    def to_csv(self, path: str) -> None:
        """Write ``iteration,log_likelihood,<names>`` (same layout as :class:`EssResult`)."""
        header = ",".join(["iteration", "log_likelihood", *self.names])
        rows = np.column_stack(
            [
                np.arange(self.samples.shape[0]),
                self.log_likelihood.reshape(-1),
                self.samples,
            ]
        )
        np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.17g")

    def mean(self) -> dict[str, float]:
        """Mean of each named latent across retained draws."""
        return {n: float(self.samples[:, j].mean()) for j, n in enumerate(self.names)}


def elliptical_slice(
    model: Any,
    num_samples: int = 1000,
    burn_in: int = 200,
    thin: int = 1,
    seed: int = 1,
) -> EssResult:
    """Sample training latents ``f`` at the model's current hyperparameters.

    Elliptical slice sampling (Murray, Adams and MacKay, 2010) targets
    ``p(f | y, theta)`` for a dense FTC Gaussian process. ``theta`` stays
    fixed: this is a conditional latent reference for Laplace and EP, not a
    joint posterior over ``(f, theta)``. ``burn_in`` draws are discarded;
    ``thin`` keeps every thin-th state afterwards.

    Dense FTC models only. Softmax multi-class returns ``(S, N, C)`` samples
    (CIP-005A); robust-max is refused (no CapPointDerivs). Raises
    :class:`gpc.GpcError` when the prior is not FTC, and :class:`TypeError`
    when the model has no elliptical-slice method.
    """
    if thin < 1:
        raise ValueError("thin must be at least 1")
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    if not hasattr(model, "elliptical_slice"):
        raise TypeError(
            f"{type(model).__name__} does not support elliptical slice sampling. "
            "Use a dense FTC model (GPRegression or GPClassification) or "
            "TranscriptionRegulation (CIP-0063). Sparse approximations, SVGP, "
            "CSvgp and DeepGP have no exact N x N prior on the training latents."
        )
    raw = model.elliptical_slice(
        num_samples=num_samples,
        burn_in=burn_in,
        thin=thin,
        seed=seed,
    )
    return EssResult(
        names=list(raw["names"]),
        samples=np.asarray(raw["samples"]),
        log_likelihood=np.asarray(raw["log_likelihood"]).reshape(-1),
    )


def control_variables(
    model: Any,
    num_samples: int = 1000,
    burn_in: int = 200,
    thin: int = 1,
    seed: int = 1,
    control_inputs: np.ndarray | None = None,
    num_control: int | None = None,
    trace_threshold: float = 0.05,
    target_accept: float = 0.25,
    max_control: int | None = None,
) -> ControlVarResult:
    """Sample training latents ``f`` with control-variable MH at fixed ``theta``.

    Titsias, Lawrence and Rattray (NIPS 2008). Dense FTC models with
    ``outputDim=1`` only. When ``control_inputs`` is ``None``, control sites are
    placed to meet ``trace_threshold`` and optionally grown during burn-in until
    the acceptance rate reaches ``target_accept``. Refusal messages match
    :func:`elliptical_slice` for sparse / non-FTC models.
    """
    if thin < 1:
        raise ValueError("thin must be at least 1")
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    if not hasattr(model, "control_variables"):
        raise TypeError(
            f"{type(model).__name__} does not support control-variable sampling. "
            "Use a dense FTC model (GPRegression or GPClassification) with a "
            "scalar output, or TranscriptionRegulation (CIP-0063). Sparse "
            "approximations, SVGP and DeepGP have no exact N x N prior on the "
            "training latents."
        )
    # CIP-0063: TranscriptionRegulation.control_variables runs the alternating sampler.
    if type(model).__name__ == "TranscriptionRegulation":
        return transcription_mcmc(
            model,
            num_samples=num_samples,
            burn_in=burn_in,
            thin=thin,
            seed=seed,
            kinetic="rw",
            control_inputs=control_inputs,
        )
    raw = model.control_variables(
        num_samples=num_samples,
        burn_in=burn_in,
        thin=thin,
        seed=seed,
        control_inputs=control_inputs,
        num_control=num_control,
        trace_threshold=trace_threshold,
        target_accept=target_accept,
        max_control=max_control,
    )
    return ControlVarResult(
        names=list(raw["names"]),
        samples=np.asarray(raw["samples"]),
        log_likelihood=np.asarray(raw["log_likelihood"]).reshape(-1),
        control_inputs=np.asarray(raw["control_inputs"]),
        accept_rate=float(raw["accept_rate"]),
        residual_trace_fraction=float(raw["residual_trace_fraction"]),
    )


@dataclass
class TranscriptionMcmcResult:
    """Output of :func:`transcription_mcmc` / TranscriptionRegulation sampling (CIP-0063)."""

    f_names: list[str]
    f: np.ndarray
    a: np.ndarray
    kinetic_names: list[str]
    kinetics: np.ndarray
    log_likelihood: np.ndarray
    control_inputs: np.ndarray
    latent_accept_rate: float
    kinetic_accept_rate: float
    kinetic: str

    def to_csv(self, path: str) -> None:
        """Write ``iteration,log_likelihood,f[...],kinetics...``."""
        header = ",".join(
            ["iteration", "log_likelihood", *self.f_names, *self.kinetic_names]
        )
        rows = np.column_stack(
            [
                np.arange(self.f.shape[0]),
                self.log_likelihood.reshape(-1),
                self.f,
                self.kinetics,
            ]
        )
        np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.17g")


def transcription_mcmc(
    model: Any,
    num_samples: int = 1000,
    burn_in: int = 200,
    thin: int = 1,
    seed: int = 1,
    kinetic: str = "rw",
    control_inputs: np.ndarray | None = None,
    num_leapfrog: int = 8,
    hmc_step_size: float = 0.05,
) -> TranscriptionMcmcResult:
    """Alternating control-variable + kinetic MCMC for :class:`TranscriptionRegulation`.

    Samples ``p(f, ψ | Y, θ)`` at fixed kernel hyperparameters (CIP-0063).
    ``kinetic`` is ``'rw'`` (Phase A) or ``'hmc'`` (Phase B).
    """
    if thin < 1:
        raise ValueError("thin must be at least 1")
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    if not hasattr(model, "sample"):
        raise TypeError(
            f"{type(model).__name__} does not support transcription MCMC. "
            "Construct gpc.models.TranscriptionRegulation first."
        )
    raw = model.sample(
        num_samples=num_samples,
        burn_in=burn_in,
        thin=thin,
        seed=seed,
        kinetic=kinetic,
        control_inputs=control_inputs,
        num_leapfrog=num_leapfrog,
        hmc_step_size=hmc_step_size,
    )
    return TranscriptionMcmcResult(
        f_names=list(raw["f_names"]),
        f=np.asarray(raw["f"]),
        a=np.asarray(raw["a"]),
        kinetic_names=list(raw["kinetic_names"]),
        kinetics=np.asarray(raw["kinetics"]),
        log_likelihood=np.asarray(raw["log_likelihood"]).reshape(-1),
        control_inputs=np.asarray(raw["control_inputs"]),
        latent_accept_rate=float(raw["latent_accept_rate"]),
        kinetic_accept_rate=float(raw["kinetic_accept_rate"]),
        kinetic=str(raw["kinetic"]),
    )


def whitened_joint_hmc(
    model: Any,
    num_samples: int = 1000,
    burn_in: int = 200,
    step_size: float = 0.1,
    num_leapfrog: int = 10,
    seed: int = 1,
    include_jacobian: bool = True,
    allow_improper: bool = False,
    fix: Sequence[str] = (),
) -> WhitenedJointResult:
    """Joint HMC on whitened latents ``eta`` and hyperparameters ``theta``.

    Targets ``p(eta, theta | y)`` with ``f = mu + U(theta).T @ eta`` (GPc
    Cholesky ``K = U.T @ U``). This is the Stan-style joint path
    ([CIP-0057](../../cip/cip0057.md)), not :func:`elliptical_slice` at fixed
    ``theta`` and not naive Gibbs. Sparse / SVGP / DeepGP models are refused.

    Attach priors with :func:`set_prior` first. ``burn_in`` adapts the step
    size (those draws are discarded). Parameters in ``fix`` are held fixed.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    if not hasattr(model, "whitened_joint_hmc"):
        raise TypeError(
            f"{type(model).__name__} does not support whitened joint HMC. "
            "Use a dense FTC model (GPRegression or GPClassification). Sparse "
            "approximations, SVGP, CSvgp and DeepGP are out of scope."
        )
    raw = model.whitened_joint_hmc(
        num_samples=num_samples,
        burn_in=burn_in,
        step_size=step_size,
        num_leapfrog=num_leapfrog,
        seed=seed,
        include_jacobian=include_jacobian,
        allow_improper=allow_improper,
        fix=list(fix),
    )
    theta = raw["theta"]
    return WhitenedJointResult(
        names=list(raw["names"]),
        names_eta=list(raw["names_eta"]),
        names_f=list(raw["names_f"]),
        names_theta=list(raw["names_theta"]),
        eta=np.asarray(raw["eta"]),
        f=np.asarray(raw["f"]),
        theta=None if theta is None else np.asarray(theta),
        log_posterior=np.asarray(raw["log_posterior"]).reshape(-1),
        accept_rate=float(raw["accept_rate"]),
        step_size=float(raw["step_size"]),
    )


def hmc(
    model: Any,
    num_samples: int = 1000,
    burn_in: int = 200,
    step_size: float = 0.1,
    num_leapfrog: int = 10,
    seed: int = 1,
    include_jacobian: bool = True,
    allow_improper: bool = False,
    fix: Sequence[str] = (),
) -> HmcResult:
    """Sample the posterior over the model's free hyperparameters with HMC.

    The step size is adapted by dual averaging over ``burn_in`` transitions
    (those draws are discarded). Parameters listed in ``fix`` are held fixed for
    the run; the model's parameters are restored afterwards. Raises
    :class:`gpc.GpcError` if the target is improper (add priors with
    :func:`set_prior`, or pass ``allow_improper=True``).
    """
    if not hasattr(model, "hmc"):
        raise TypeError(
            f"{type(model).__name__} does not support HMC. Mini-batch ELBOs "
            "(DeepGP, SVGP, stochastic Bayesian GPLVM) are noisy, which breaks "
            "the accept step; use GPRegression, SparseGPRegression, GPLVM, "
            "BayesianGPLVM or MRD."
        )
    raw = model.hmc(
        num_samples=num_samples,
        burn_in=burn_in,
        step_size=step_size,
        num_leapfrog=num_leapfrog,
        seed=seed,
        include_jacobian=include_jacobian,
        allow_improper=allow_improper,
        fix=list(fix),
    )
    return HmcResult(
        names=list(raw["names"]),
        samples=np.asarray(raw["samples"]),
        log_posterior=np.asarray(raw["log_posterior"]).reshape(-1),
        accept_rate=float(raw["accept_rate"]),
        step_size=float(raw["step_size"]),
    )


@dataclass
class InlaResult:
    """Output of :func:`inla`.

    ``mean`` and ``variance`` are the mixture latent predictive moments at the
    requested test inputs. ``mode`` is the optimiser-space MAP of the sampling
    target; ``weights`` sum to one over the design.
    """

    mean: np.ndarray
    variance: np.ndarray
    design: str
    num_points: int
    num_hyperparameters: int
    effective_sample_size: float
    num_dropped: int
    weights: np.ndarray
    log_posterior: np.ndarray
    mode: np.ndarray


def inla(
    model: Any,
    Xtest: np.ndarray,
    design: str = "auto",
    optimise: bool = True,
    n_samples: int = 500,
    seed: int = 0,
    skew: bool = True,
    grid_step: float = 1.5,
    grid_cutoff: float = 9.0,
) -> InlaResult:
    """Integrate over hyperparameters of a Laplace GP (CIP-0044).

    The model must use Laplace inference. Attach priors with :func:`set_prior`
    first; every free hyperparameter needs a prior or a bounded transform.
    Returns latent predictive moments at ``Xtest`` mixed over the design.
    """
    if not hasattr(model, "inla"):
        raise TypeError(
            f"{type(model).__name__} does not support INLA. Use "
            "GPClassification(..., inference='laplace') or GPRegression with a "
            "non-Gaussian likelihood and inference='laplace'."
        )
    raw = model.inla(
        np.asarray(Xtest, dtype=float),
        design=design,
        optimise=optimise,
        n_samples=n_samples,
        seed=seed,
        skew=skew,
        grid_step=grid_step,
        grid_cutoff=grid_cutoff,
    )
    return InlaResult(
        mean=np.asarray(raw["mean"]),
        variance=np.asarray(raw["variance"]),
        design=str(raw["design"]),
        num_points=int(raw["num_points"]),
        num_hyperparameters=int(raw["num_hyperparameters"]),
        effective_sample_size=float(raw["effective_sample_size"]),
        num_dropped=int(raw["num_dropped"]),
        weights=np.asarray(raw["weights"], dtype=float),
        log_posterior=np.asarray(raw["log_posterior"], dtype=float),
        mode=np.asarray(raw["mode"], dtype=float),
    )
