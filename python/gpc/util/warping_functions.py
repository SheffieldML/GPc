"""Output warping functions for WarpedGP (CIP-0052).

Matches GPy ``GPy.util.warping_functions``: ``TanhFunction``, ``LogFunction``,
and ``IdentityFunction``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class WarpingFunction:
    """Base class for monotonic output warping functions ``z = f(y)``."""

    def f(self, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fgrad_y(self, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def f_inv(self, z: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        raise NotImplementedError

    def log_jacobian(self, y: np.ndarray) -> float:
        grad = np.maximum(self.fgrad_y(y), 1e-300)
        return float(np.sum(np.log(grad)))

    def get_params(self) -> np.ndarray:
        return np.empty(0, dtype=np.float64)

    def set_params(self, params: np.ndarray) -> None:
        pass


class IdentityFunction(WarpingFunction):
    """Identity warping ``f(y) = y``."""

    def f(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=np.float64).copy()

    def fgrad_y(self, y: np.ndarray) -> np.ndarray:
        return np.ones_like(np.asarray(y, dtype=np.float64))

    def f_inv(self, z: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        return np.asarray(z, dtype=np.float64).copy()


class LogFunction(WarpingFunction):
    """Logarithmic warping ``f(y) = log(y)`` for positive targets ``y > 0``."""

    def f(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        if np.any(arr <= 0.0):
            raise ValueError("LogFunction requires strictly positive targets y > 0")
        return np.log(arr)

    def fgrad_y(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        return 1.0 / arr

    def f_inv(self, z: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        return np.exp(np.asarray(z, dtype=np.float64))


class TanhFunction(WarpingFunction):
    """Sum-of-tanh warping (Snelson et al. 2004; GPy ``TanhFunction``):

    ``f(y) = d * y + sum_k a_k * tanh(b_k * (y + c_k))``

    with ``a_k > 0``, ``b_k > 0``, ``d > 0`` so ``f`` is strictly increasing.
    """

    def __init__(
        self,
        n_terms: int = 3,
        psi: Optional[np.ndarray] = None,
        d: float = 1.0,
    ) -> None:
        self.n_terms = int(n_terms)
        if psi is None:
            self.psi = np.ones((self.n_terms, 3), dtype=np.float64)
            self.psi[:, 0] = 0.5
            self.psi[:, 1] = 1.0
            self.psi[:, 2] = np.linspace(-1.0, 1.0, self.n_terms)
        else:
            self.psi = np.asarray(psi, dtype=np.float64).copy()
            self.n_terms = self.psi.shape[0]
        self.d = float(d)

    def f(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        z = self.d * arr.copy()
        for k in range(self.n_terms):
            a, b, c = self.psi[k]
            z = z + a * np.tanh(b * (arr + c))
        return z

    def fgrad_y(self, y: np.ndarray) -> np.ndarray:
        arr = np.asarray(y, dtype=np.float64)
        grad = np.full_like(arr, self.d)
        for k in range(self.n_terms):
            a, b, c = self.psi[k]
            t = np.tanh(b * (arr + c))
            grad = grad + a * b * (1.0 - t * t)
        return grad

    def f_inv(self, z: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        target = np.asarray(z, dtype=np.float64)
        cur = target / max(self.d, 1e-6) if y is None else np.asarray(y, dtype=np.float64).copy()
        for _ in range(50):
            res = self.f(cur) - target
            if np.max(np.abs(res)) < 1e-12:
                break
            g = np.maximum(self.fgrad_y(cur), 1e-12)
            cur = cur - res / g
        return cur

    def get_params(self) -> np.ndarray:
        # Unconstrained: log(d), log(a_k), log(b_k), c_k
        parts = [np.array([np.log(max(self.d, 1e-12))])]
        for k in range(self.n_terms):
            a, b, c = self.psi[k]
            parts.append(np.array([np.log(max(a, 1e-12)), np.log(max(b, 1e-12)), c]))
        return np.concatenate(parts)

    def set_params(self, params: np.ndarray) -> None:
        p = np.asarray(params, dtype=np.float64)
        self.d = float(np.exp(np.clip(p[0], -20.0, 20.0)))
        for k in range(self.n_terms):
            idx = 1 + 3 * k
            self.psi[k, 0] = float(np.exp(np.clip(p[idx], -20.0, 20.0)))
            self.psi[k, 1] = float(np.exp(np.clip(p[idx + 1], -20.0, 20.0)))
            self.psi[k, 2] = float(p[idx + 2])


__all__ = ["WarpingFunction", "IdentityFunction", "LogFunction", "TanhFunction"]
