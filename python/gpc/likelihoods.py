"""GPy-facing observation likelihood constructors (CIP-003A / REQ-001B).

Thin façades over C++ ``CNoise`` families. Densities evaluate in the C++ core
via ``gpc._gpc.noise_log_density``.

Example::

    import gpc
    lik = gpc.likelihoods.SkewGaussian(variance=0.1, alpha=2.0)
    print(lik.logpdf(f=0.0, y=0.5))
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from . import _gpc


def _as1d(a: Any) -> np.ndarray:
    return np.asarray(a, dtype=float).reshape(-1)


class Likelihood:
    """Base: stream ``type`` string plus parameter dict for C++ oracles."""

    type: str = "gaussian"
    params: dict[str, float]

    def __init__(self, type: str = "gaussian", **params: float) -> None:
        self.type = type
        self.params = {k: float(v) for k, v in params.items()}

    def logpdf(self, f: Any, y: Any) -> np.ndarray:
        """Elementwise ``log p(y|f)`` via the C++ Laplace density oracle."""
        return _gpc.noise_log_density(self.type, _as1d(y), _as1d(f), self.params)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, **self.params}


class Gaussian(Likelihood):
    def __init__(self, variance: float = 1.0) -> None:
        super().__init__("gaussian", variance=variance)
        self.variance = float(variance)


class Bernoulli(Likelihood):
    """Bernoulli with probit link (GPy Bernoulli / GPc ``CProbitNoise``)."""

    def __init__(self) -> None:
        super().__init__("probit")


class SkewGaussian(Likelihood):
    def __init__(self, variance: float = 1.0, alpha: float = 0.0) -> None:
        super().__init__("skew_gaussian", variance=variance, alpha=alpha)
        self.variance = float(variance)
        self.alpha = float(alpha)


class SkewExponential(Likelihood):
    def __init__(self, rate: float = 1.0, alpha: float = 0.0) -> None:
        super().__init__("skew_exponential", rate=rate, alpha=alpha)
        self.rate = float(rate)
        self.alpha = float(alpha)


class StudentT(Likelihood):
    def __init__(self, variance: float = 1.0, deg_free: float = 5.0) -> None:
        super().__init__("student_t", variance=variance, deg_free=deg_free)
        self.variance = float(variance)
        self.deg_free = float(deg_free)


class Poisson(Likelihood):
    def __init__(self) -> None:
        super().__init__("poisson")


class Binomial(Likelihood):
    def __init__(self, num_trials: int = 1) -> None:
        super().__init__("binomial", num_trials=float(num_trials))
        self.num_trials = int(num_trials)


class Exponential(Likelihood):
    def __init__(self) -> None:
        super().__init__("exponential")


class Gamma(Likelihood):
    def __init__(self, beta: float = 1.0) -> None:
        super().__init__("gamma", beta=beta)
        self.beta = float(beta)


# --- CIP-004E: Composable link functions (GPy.likelihoods.link_functions) ---


class _LinkFunction:
    """Base class for C++-backed link functions (CIP-004E)."""

    spec: str

    def _eval(self, f: Any, order: int) -> np.ndarray:
        arr = np.asarray(f, dtype=float)
        out = np.asarray(_gpc.link_eval(self.spec, arr.reshape(-1), order), dtype=float)
        return out.reshape(arr.shape)

    def transf(self, f: Any) -> np.ndarray:
        return self._eval(f, 0)

    def dtransf_df(self, f: Any) -> np.ndarray:
        return self._eval(f, 1)

    def d2transf_df2(self, f: Any) -> np.ndarray:
        return self._eval(f, 2)

    def d3transf_df3(self, f: Any) -> np.ndarray:
        return self._eval(f, 3)


class _IdentityLink(_LinkFunction):
    spec = "identity"


class _ProbitLink(_LinkFunction):
    spec = "probit"


class _ScaledProbitLink(_LinkFunction):
    def __init__(self, nu: float = 1.0) -> None:
        if nu <= 0.0:
            raise ValueError("ScaledProbit requires nu > 0")
        self.nu = float(nu)
        self.spec = f"scaled_probit:{self.nu!r}"


class _CloglogLink(_LinkFunction):
    spec = "cloglog"


class _LogLink(_LinkFunction):
    spec = "log"


class _LogEx1Link(_LinkFunction):
    spec = "log_ex_1"


class _ReciprocalLink(_LinkFunction):
    spec = "reciprocal"


class _HeavisideLink(_LinkFunction):
    spec = "heaviside"


class _LinkFunctionsNamespace:
    """GPy-compatible ``gpc.likelihoods.link_functions`` namespace (CIP-004E)."""

    GPTransformation = _LinkFunction
    Identity = _IdentityLink
    Probit = _ProbitLink
    ScaledProbit = _ScaledProbitLink
    Cloglog = _CloglogLink
    Log = _LogLink
    Log_ex_1 = _LogEx1Link
    Reciprocal = _ReciprocalLink
    Heaviside = _HeavisideLink


link_functions = _LinkFunctionsNamespace()


class _LinkedScalarLikelihood(Likelihood):
    """Scalar likelihood supporting ``gp_link`` and 1st..3rd f-derivatives (CIP-004E)."""

    def __init__(self, type: str, gp_link: Any = None, **params: float) -> None:
        super().__init__(type, **params)
        self.gp_link = gp_link

    def _call_params(self) -> dict[str, Any]:
        d: dict[str, Any] = dict(self.params)
        if self.gp_link is not None:
            d["gp_link"] = self.gp_link.spec if hasattr(self.gp_link, "spec") else str(self.gp_link)
        return d

    def logpdf(self, f: Any, y: Any) -> np.ndarray:
        return _gpc.noise_log_density(self.type, _as1d(y), _as1d(f), self._call_params())

    def dlogpdf_df(self, f: Any, y: Any) -> np.ndarray:
        return _gpc.noise_laplace_derivs(self.type, _as1d(y), _as1d(f), self._call_params())[1]

    def d2logpdf_df2(self, f: Any, y: Any) -> np.ndarray:
        return _gpc.noise_laplace_derivs(self.type, _as1d(y), _as1d(f), self._call_params())[2]

    def d3logpdf_df3(self, f: Any, y: Any) -> np.ndarray:
        return _gpc.noise_laplace_derivs(self.type, _as1d(y), _as1d(f), self._call_params())[3]


class LogGaussian(_LinkedScalarLikelihood):
    """Log-Gaussian likelihood matching ``GPy.likelihoods.loggaussian.LogGaussian``."""

    def __init__(self, gp_link: Any = None, sigma: float = 1.0) -> None:
        if gp_link is None:
            gp_link = link_functions.Identity()
        super().__init__("log_gaussian", gp_link=gp_link, sigma=sigma)
        self.sigma = float(sigma)
        self.variance = self.sigma * self.sigma


class Weibull(_LinkedScalarLikelihood):
    """Weibull likelihood matching ``GPy.likelihoods.weibull.Weibull``."""

    def __init__(self, gp_link: Any = None, beta: float = 1.0) -> None:
        if gp_link is None:
            gp_link = link_functions.Log()
        super().__init__("weibull", gp_link=gp_link, beta=beta)
        self.beta = float(beta)


class LogLogistic(_LinkedScalarLikelihood):
    """Log-Logistic likelihood matching ``GPy.likelihoods.loglogistic.LogLogistic``."""

    def __init__(self, gp_link: Any = None, r: float = 1.0) -> None:
        if gp_link is None:
            gp_link = link_functions.Log()
        super().__init__("log_logistic", gp_link=gp_link, r=r)
        self.r = float(r)


# --- CIP-004F: MixedNoise and MultioutputLikelihood ---


class MixedNoise(Likelihood):
    """Per-output observation likelihoods matching ``GPy.likelihoods.MixedNoise`` (CIP-004F).

    Dispatches per output channel by grouping rows on ``Y_metadata['output_index']``
    (contiguous channel slices rather than per-datum branching). Supports both
    all-Gaussian channels (exact inference parity with GPy) and mixed non-Gaussian
    channels for ``logpdf`` evaluation.
    """

    def __init__(self, likelihoods_list: Any, name: str = "mixed_noise") -> None:
        liks = list(likelihoods_list)
        if not liks:
            raise ValueError("MixedNoise requires a non-empty list of likelihoods")
        super().__init__("mixed_noise")
        self.likelihoods_list = liks
        self.name = str(name)

    @property
    def is_all_gaussian(self) -> bool:
        return all(isinstance(l, Gaussian) for l in self.likelihoods_list)

    def _output_index(self, Y_metadata: Any) -> np.ndarray:
        if Y_metadata is None or "output_index" not in Y_metadata:
            raise ValueError("MixedNoise requires Y_metadata['output_index']")
        ind = np.asarray(Y_metadata["output_index"], dtype=int).reshape(-1)
        if ind.size > 0 and (ind.min() < 0 or ind.max() >= len(self.likelihoods_list)):
            raise IndexError(
                f"output_index out of range [0, {len(self.likelihoods_list) - 1}]"
            )
        return ind

    def gaussian_variance(self, Y_metadata: Any) -> np.ndarray:
        if not self.is_all_gaussian:
            raise TypeError("gaussian_variance requires all child likelihoods to be Gaussian")
        ind = self._output_index(Y_metadata)
        variance = np.zeros(ind.size, dtype=float)
        for j, lik in enumerate(self.likelihoods_list):
            mask = ind == j
            if np.any(mask):
                variance[mask] = lik.variance
        return variance

    def exact_inference_gradients(self, dL_dKdiag: Any, Y_metadata: Any) -> np.ndarray:
        if not self.is_all_gaussian:
            raise TypeError("exact_inference_gradients requires all child likelihoods to be Gaussian")
        ind = self._output_index(Y_metadata)
        d = np.asarray(dL_dKdiag, dtype=float).reshape(-1)
        return np.array(
            [float(d[ind == j].sum()) for j in range(len(self.likelihoods_list))],
            dtype=float,
        )

    def predictive_values(
        self, mu: Any, var: Any, full_cov: bool = False, Y_metadata: Any = None
    ) -> tuple[np.ndarray, np.ndarray]:
        mu_arr = np.asarray(mu, dtype=float)
        var_arr = np.array(var, dtype=float, copy=True)
        noise_var = self.gaussian_variance(Y_metadata)
        if full_cov:
            var_arr += np.diag(noise_var)
        else:
            var_arr += noise_var.reshape(var_arr.shape)
        return mu_arr, var_arr

    def log_predictive_density(
        self, y_test: Any, mu_star: Any, var_star: Any, Y_metadata: Any = None
    ) -> np.ndarray:
        ind = self._output_index(Y_metadata)
        y_arr = np.asarray(y_test, dtype=float)
        mu_arr = np.asarray(mu_star, dtype=float)
        var_arr = np.asarray(var_star, dtype=float)
        lpd = np.zeros_like(y_arr, dtype=float)
        for j, lik in enumerate(self.likelihoods_list):
            mask = ind == j
            if not np.any(mask):
                continue
            if isinstance(lik, Gaussian):
                tot_var = var_arr[mask] + lik.variance
                lpd[mask] = (
                    -0.5 * np.log(2.0 * np.pi * tot_var)
                    - 0.5 * ((y_arr[mask] - mu_arr[mask]) ** 2) / tot_var
                )
            else:
                lpd[mask] = lik.logpdf(mu_arr[mask], y_arr[mask]).reshape(y_arr[mask].shape)
        return lpd

    def logpdf(self, f: Any, y: Any, Y_metadata: Any = None) -> np.ndarray:
        """Elementwise ``log p(y|f)`` dispatched per output channel (contiguous slices)."""
        ind = self._output_index(Y_metadata)
        f_arr = _as1d(f)
        y_arr = _as1d(y)
        out = np.empty_like(f_arr, dtype=float)
        for j, lik in enumerate(self.likelihoods_list):
            mask = ind == j
            if np.any(mask):
                out[mask] = lik.logpdf(f_arr[mask], y_arr[mask])
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "mixed_noise",
            "name": self.name,
            "likelihoods_list": [l.to_dict() for l in self.likelihoods_list],
        }


class MultioutputLikelihood(MixedNoise):
    """Alias matching ``GPy.likelihoods.MultioutputLikelihood`` (CIP-004F)."""

    pass


class _MultiClass(Likelihood):
    """Block likelihood over ``K`` latent functions per datum (CIP-003E).

    Targets are integer labels ``0..K-1`` or one-hot ``N x K``; the C++ core always
    works with one-hot targets and the conversion happens at this boundary.
    """

    num_classes: int

    def _call_params(self) -> dict[str, Any]:
        raise NotImplementedError

    def _check(self, mu: np.ndarray, var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = np.atleast_2d(np.asarray(mu, dtype=float))
        var = np.atleast_2d(np.asarray(var, dtype=float))
        if mu.shape != var.shape or mu.shape[1] != self.num_classes:
            raise ValueError(f"mu and var must both be N x {self.num_classes}")
        return mu, var

    def expected_loglik(self, y: Any, mu: Any, var: Any) -> np.ndarray:
        """Per-row ``E_q[log p(y|f)]`` with ``q = N(mu, diag(var))`` (C++ oracle)."""
        mu, var = self._check(mu, var)
        return _gpc.multiclass_expected_loglik(
            self.type, np.asarray(y, dtype=float), mu, var, **self._call_params()
        )

    def predict_proba(self, mu: Any, var: Any) -> np.ndarray:
        """Class probabilities (N x K) for marginals ``N(mu, var)`` (C++ oracle)."""
        mu, var = self._check(mu, var)
        return _gpc.multiclass_predict_proba(self.type, mu, var, **self._call_params())

    def _labels(self, y: Any) -> np.ndarray:
        y = np.asarray(y, dtype=float)
        if y.ndim == 2 and y.shape[1] == self.num_classes:
            return np.argmax(y, axis=1)
        lab = y.reshape(-1)
        if np.any(lab != np.floor(lab)) or lab.min() < 0 or lab.max() >= self.num_classes:
            raise ValueError(f"labels must be integers in 0..{self.num_classes - 1}")
        return lab.astype(int)


class RobustMax(_MultiClass):
    """Robust-max multi-class likelihood (Hernandez-Lobato et al., 2011).

    ``p(y=c|f) = 1 - eps`` if ``c`` is the argmax of ``f`` and ``eps / (K - 1)``
    otherwise. ``eps`` is fixed, not learned.
    """

    def __init__(self, num_classes: int, eps: float = 1e-3) -> None:
        if int(num_classes) < 2:
            raise ValueError("num_classes must be at least 2")
        if not 0.0 < float(eps) < 1.0:
            raise ValueError("eps must be in (0, 1)")
        super().__init__("robustmax", num_classes=num_classes, eps=eps)
        self.num_classes = int(num_classes)
        self.eps = float(eps)

    def _call_params(self) -> dict[str, Any]:
        return {"num_classes": self.num_classes, "eps": self.eps}

    def logpdf(self, f: Any, y: Any) -> np.ndarray:
        """Row-wise ``log p(y|f)`` for ``f`` of shape ``N x K``."""
        f = np.atleast_2d(np.asarray(f, dtype=float))
        lab = self._labels(y)
        hit = np.argmax(f, axis=1) == lab
        return np.where(hit, np.log1p(-self.eps), np.log(self.eps / (self.num_classes - 1)))


class Softmax(_MultiClass):
    """Softmax multi-class likelihood; expectations use fixed Monte Carlo draws.

    ``num_samples`` antithetic draws (seeded by ``seed``) are held fixed, so the
    objective is a deterministic function of the variational parameters.
    """

    def __init__(self, num_classes: int, num_samples: int = 256, seed: int = 12345) -> None:
        if int(num_classes) < 2:
            raise ValueError("num_classes must be at least 2")
        if int(num_samples) < 2:
            raise ValueError("num_samples must be at least 2")
        super().__init__("softmax", num_classes=num_classes, num_samples=num_samples, seed=seed)
        self.num_classes = int(num_classes)
        self.num_samples = int(num_samples)
        self.seed = int(seed)

    def _call_params(self) -> dict[str, Any]:
        return {"num_classes": self.num_classes, "samples": self.num_samples, "seed": self.seed}

    def logpdf(self, f: Any, y: Any) -> np.ndarray:
        """Row-wise ``log p(y|f)`` for ``f`` of shape ``N x K``."""
        f = np.atleast_2d(np.asarray(f, dtype=float))
        lab = self._labels(y)
        m = f.max(axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(f - m).sum(axis=1))
        return f[np.arange(f.shape[0]), lab] - lse


def from_dict(d: Mapping[str, Any]) -> Likelihood:
    """Build a likelihood from a ``{type, ...params}`` mapping."""
    t = str(d.get("type", "gaussian")).lower()
    if t == "gaussian":
        return Gaussian(variance=float(d.get("variance", 1.0)))
    if t in ("probit", "bernoulli"):
        return Bernoulli()
    if t in ("skew_gaussian", "skewgaussian"):
        return SkewGaussian(
            variance=float(d.get("variance", 1.0)),
            alpha=float(d.get("alpha", 0.0)),
        )
    if t in ("skew_exponential", "skewexponential"):
        return SkewExponential(
            rate=float(d.get("rate", 1.0)),
            alpha=float(d.get("alpha", 0.0)),
        )
    if t in ("student_t", "studentt"):
        return StudentT(
            variance=float(d.get("variance", 1.0)),
            deg_free=float(d.get("deg_free", 5.0)),
        )
    if t == "poisson":
        return Poisson()
    if t == "binomial":
        return Binomial(num_trials=int(d.get("num_trials", 1)))
    if t == "exponential":
        return Exponential()
    if t == "gamma":
        return Gamma(beta=float(d.get("beta", 1.0)))
    if t == "log_gaussian":
        return LogGaussian(sigma=float(d.get("sigma", 1.0)))
    if t == "weibull":
        return Weibull(beta=float(d.get("beta", 1.0)))
    if t == "log_logistic":
        return LogLogistic(r=float(d.get("r", 1.0)))
    if t in ("mixed_noise", "multioutput_likelihood"):
        liks = [from_dict(sub) for sub in d["likelihoods_list"]]
        return MixedNoise(liks, name=str(d.get("name", "mixed_noise")))
    if t in ("robustmax", "robust_max"):
        return RobustMax(num_classes=int(d["num_classes"]), eps=float(d.get("eps", 1e-3)))
    if t == "softmax":
        return Softmax(
            num_classes=int(d["num_classes"]),
            num_samples=int(d.get("num_samples", 256)),
            seed=int(d.get("seed", 12345)),
        )
    raise ValueError(f"Unknown likelihood type {t!r}")


__all__ = [
    "Likelihood",
    "Gaussian",
    "Bernoulli",
    "SkewGaussian",
    "SkewExponential",
    "StudentT",
    "Poisson",
    "Binomial",
    "Exponential",
    "Gamma",
    "LogGaussian",
    "Weibull",
    "LogLogistic",
    "MixedNoise",
    "MultioutputLikelihood",
    "link_functions",
    "RobustMax",
    "Softmax",
    "from_dict",
]
