"""Prior distributions matching ``GPy.priors`` (CIP-004D).

Every distribution delegates ``lnpdf`` and ``lnpdf_grad`` to the C++ ``CDist``
implementations in ``gpc._core``, and exposes a ``spec`` string that attaches
directly to GPc models via ``model.set_prior(path, prior)`` or
``gpc.inference.set_prior(model, path, prior)``.
"""

from __future__ import annotations

from typing import Union

import numpy as np

from . import _gpc


def _eval_scalar_or_array(fn, spec: str, x: Union[float, np.ndarray]):
    arr = np.asarray(x, dtype=float)
    is_scalar = arr.ndim == 0
    out = np.asarray(fn(spec, np.atleast_1d(arr)), dtype=float)
    if is_scalar:
        return float(out.ravel()[0])
    return out.reshape(arr.shape)


class Prior:
    """Base class for GPc prior distributions."""

    spec: str

    def lnpdf(self, x):
        return _eval_scalar_or_array(_gpc.prior_lnpdf, self.spec, x)

    def lnpdf_grad(self, x):
        return _eval_scalar_or_array(_gpc.prior_lnpdf_grad, self.spec, x)


class Gaussian(Prior):
    """Gaussian prior N(mu, sigma^2)."""

    def __init__(self, mu: float, sigma: float):
        if sigma <= 0.0:
            raise ValueError("Gaussian prior requires sigma > 0")
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.sigma2 = self.sigma * self.sigma
        self.spec = f"normal:{self.mu!r},{self.sigma!r}"


class Gamma(Prior):
    """Gamma prior Gamma(a, b) with shape ``a`` and rate ``b``."""

    def __init__(self, a: float, b: float):
        if a <= 0.0 or b <= 0.0:
            raise ValueError("Gamma prior requires a > 0 and b > 0")
        self.a = float(a)
        self.b = float(b)
        self.spec = f"gamma:{self.a!r},{self.b!r}"

    @classmethod
    def from_EV(cls, E: float, V: float) -> "Gamma":
        """Construct a Gamma prior from expectation ``E`` and variance ``V``."""
        a = (E * E) / V
        b = E / V
        return cls(a, b)


class LogGaussian(Prior):
    """Log-Gaussian prior LogN(mu, sigma^2) on x > 0."""

    def __init__(self, mu: float, sigma: float):
        if sigma <= 0.0:
            raise ValueError("LogGaussian prior requires sigma > 0")
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.sigma2 = self.sigma * self.sigma
        self.spec = f"loggaussian:{self.mu!r},{self.sigma!r}"


class HalfT(Prior):
    """Half-Student-t prior HalfT(A, nu) on x > 0."""

    def __init__(self, A: float, nu: float):
        if A <= 0.0 or nu <= 0.0:
            raise ValueError("HalfT prior requires A > 0 and nu > 0")
        self.A = float(A)
        self.nu = float(nu)
        self.spec = f"halft:{self.A!r},{self.nu!r}"


class InverseGamma(Prior):
    """Inverse-Gamma prior IG(a, b) on x > 0."""

    def __init__(self, a: float, b: float):
        if a <= 0.0 or b <= 0.0:
            raise ValueError("InverseGamma prior requires a > 0 and b > 0")
        self.a = float(a)
        self.b = float(b)
        self.spec = f"invgamma:{self.a!r},{self.b!r}"


class Uniform(Prior):
    """Uniform prior U(lower, upper)."""

    def __init__(self, lower: float, upper: float):
        if not (lower < upper):
            raise ValueError("Uniform prior requires lower < upper")
        self.lower = float(lower)
        self.upper = float(upper)
        self.spec = f"uniform:{self.lower!r},{self.upper!r}"


class Exponential(Prior):
    """Exponential prior Exp(l) with rate ``l`` on x > 0."""

    def __init__(self, l: float):
        if l <= 0.0:
            raise ValueError("Exponential prior requires l > 0")
        self.l = float(l)
        self.spec = f"exponential:{self.l!r}"


class StudentT(Prior):
    """Student-t prior t(mu, sigma, nu)."""

    def __init__(self, mu: float, sigma: float, nu: float):
        if sigma <= 0.0 or nu <= 0.0:
            raise ValueError("StudentT prior requires sigma > 0 and nu > 0")
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.nu = float(nu)
        self.sigma2 = self.sigma * self.sigma
        self.spec = f"studentt:{self.mu!r},{self.sigma!r},{self.nu!r}"


class MultivariateGaussian(Prior):
    """Multivariate Gaussian prior N(mu, var)."""

    def __init__(self, mu, var):
        self.mu = np.asarray(mu, dtype=float).ravel()
        self.var = np.asarray(var, dtype=float)
        if self.var.ndim != 2 or self.var.shape != (self.mu.size, self.mu.size):
            raise ValueError("MultivariateGaussian requires var with shape (D, D) matching mu")
        self.spec = ""

    def lnpdf(self, x):
        return float(_gpc.mvgaussian_lnpdf(self.mu, self.var, np.asarray(x, dtype=float).ravel()))

    def lnpdf_grad(self, x):
        return np.asarray(
            _gpc.mvgaussian_lnpdf_grad(self.mu, self.var, np.asarray(x, dtype=float).ravel()),
            dtype=float,
        )


__all__ = [
    "Prior",
    "Gaussian",
    "Gamma",
    "LogGaussian",
    "HalfT",
    "InverseGamma",
    "Uniform",
    "Exponential",
    "StudentT",
    "MultivariateGaussian",
]
