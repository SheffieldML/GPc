"""Input warping functions for InputWarpedGP (CIP-0052).

Matches GPy ``GPy.util.input_warping_functions``: ``KumarWarping`` and
``IdentityWarping``.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class InputWarpingFunction:
    """Base class for input warping functions ``X_warped = f(X)``."""

    def f(self, X: np.ndarray, test_data: bool = False) -> np.ndarray:
        raise NotImplementedError

    def get_params(self) -> np.ndarray:
        return np.empty(0, dtype=np.float64)

    def set_params(self, params: np.ndarray) -> None:
        pass


class IdentityWarping(InputWarpingFunction):
    """Identity input warping ``f(X) = X``."""

    def f(self, X: np.ndarray, test_data: bool = False) -> np.ndarray:
        return np.asarray(X, dtype=np.float64).copy()


class KumarWarping(InputWarpingFunction):
    """Kumaraswamy CDF input warping (Snoek et al. 2014; GPy ``KumarWarping``):

    Normalises inputs to ``[epsilon, 1 - epsilon]`` and warps selected columns via
    ``f(x) = 1 - (1 - x^a)^b`` with ``a > 0``, ``b > 0``.
    """

    def __init__(
        self,
        X: np.ndarray,
        warping_indices: Optional[Sequence[int]] = None,
        epsilon: float = 1e-6,
        params: Optional[np.ndarray] = None,
    ) -> None:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        self.epsilon = float(epsilon)
        self.warping_indices = (
            list(range(X_arr.shape[1])) if warping_indices is None else [int(i) for i in warping_indices]
        )
        # Match GPy's normalisation to [epsilon, 1 - epsilon]
        xmin = X_arr.min(axis=0)
        xmax = X_arr.max(axis=0)
        self.Xmin = xmin - self.epsilon
        self.Xmax = xmax + self.epsilon
        self.X_normalized = (X_arr - self.Xmin) / (self.Xmax - self.Xmin)
        if params is None:
            self.params = np.ones((len(self.warping_indices), 2), dtype=np.float64)
        else:
            self.params = np.asarray(params, dtype=np.float64).copy()

    def f(self, X: np.ndarray, test_data: bool = False) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        X_warped = X_arr.copy()
        if test_data:
            X_norm = (X_arr - self.Xmin) / (self.Xmax - self.Xmin)
            X_norm = np.clip(X_norm, self.epsilon, 1.0 - self.epsilon)
        else:
            X_norm = self.X_normalized
        for i_seq, i_fea in enumerate(self.warping_indices):
            a, b = self.params[i_seq, 0], self.params[i_seq, 1]
            X_warped[:, i_fea] = 1.0 - np.power(1.0 - np.power(X_norm[:, i_fea], a), b)
        return X_warped

    def get_params(self) -> np.ndarray:
        return np.log(np.maximum(self.params.ravel(), 1e-12))

    def set_params(self, params: np.ndarray) -> None:
        p = np.asarray(params, dtype=np.float64)
        self.params = np.exp(np.clip(p, -10.0, 10.0)).reshape(len(self.warping_indices), 2)


__all__ = ["InputWarpingFunction", "IdentityWarping", "KumarWarping"]
