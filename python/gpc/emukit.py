"""Optional Emukit-facing surrogate wrapper for ``gpc`` models (CIP-0061).

Duck-types Emukit's ``IModel`` surface so Bayesian-optimisation / experimental-design
loops can use ``GPRegression`` or ``SparseGPRegression`` as the surrogate. Emukit is
**not** imported here; install ``GPyc[emukit]`` (or ``emukit``) only when running BO
recipes or the optional smoke tests.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, MutableMapping, Optional, Tuple

import numpy as np

from . import models as models_mod

__all__ = ["GPcModelWrapper"]


def _as_2d(a: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(a, dtype=np.float64)
    if out.ndim == 1:
        out = out[:, None]
    if out.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {out.shape}")
    return np.ascontiguousarray(out)


class GPcModelWrapper:
    """Thin Emukit-style ``IModel`` adapter over a ``gpc`` regression model.

    GPc façades do not expose GPy's ``set_XY``. On ``set_data`` this wrapper
    rebuilds the underlying model with the same factory kwargs and, when
    possible, re-applies hyperparameter values via ``param_paths`` /
    ``get_by_path`` / ``set_by_path``.

    Parameters
    ----------
    model
        An already-constructed ``GPRegression`` or ``SparseGPRegression``.
    X, Y
        Initial training data (``n × d`` and ``n × 1``). The wrapper owns these
        arrays for Emukit's ``.X`` / ``.Y`` properties.
    model_factory
        Callable ``(X, Y) -> model`` used on every ``set_data``. Defaults to a
        factory that rebuilds the same class with ``factory_kwargs``.
    factory_kwargs
        Extra kwargs for the default factory (e.g. ``kernel=``). For sparse
        models prefer :meth:`from_sparse_regression`, which passes ``Z``
        positionally.
    optimize_iters
        Default iteration budget for ``optimize()``.
    """

    def __init__(
        self,
        model: Any,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        model_factory: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
        factory_kwargs: Optional[Mapping[str, Any]] = None,
        optimize_iters: int = 50,
    ) -> None:
        self._X = _as_2d(X, "X")
        self._Y = _as_2d(Y, "Y")
        if self._X.shape[0] != self._Y.shape[0]:
            raise ValueError(
                f"X and Y row counts differ: {self._X.shape[0]} vs {self._Y.shape[0]}"
            )
        self._optimize_iters = int(optimize_iters)
        self._factory_kwargs: MutableMapping[str, Any] = dict(factory_kwargs or {})
        self._model_cls = type(model)
        if model_factory is not None:
            self._model_factory = model_factory
        else:
            cls = self._model_cls
            kw = dict(self._factory_kwargs)

            def _default_factory(x: np.ndarray, y: np.ndarray, _cls=cls, _kw=kw) -> Any:
                return _cls(x, y, **_kw)

            self._model_factory = _default_factory
        self.model = model

    @classmethod
    def from_regression(
        cls,
        X: np.ndarray,
        Y: np.ndarray,
        *,
        kernel: Any = "rbf",
        optimize_iters: int = 50,
        **kwargs: Any,
    ) -> "GPcModelWrapper":
        """Build a wrapper around a fresh ``GPRegression``."""
        X2 = _as_2d(X, "X")
        Y2 = _as_2d(Y, "Y")
        factory_kwargs = {"kernel": kernel, **kwargs}
        model = models_mod.GPRegression(X2, Y2, **factory_kwargs)
        return cls(
            model,
            X2,
            Y2,
            factory_kwargs=factory_kwargs,
            optimize_iters=optimize_iters,
        )

    @classmethod
    def from_sparse_regression(
        cls,
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        *,
        kernel: Any = "rbf",
        approx: str = "dtcvar",
        optimize_iters: int = 50,
        **kwargs: Any,
    ) -> "GPcModelWrapper":
        """Build a wrapper around a fresh ``SparseGPRegression``."""
        X2 = _as_2d(X, "X")
        Y2 = _as_2d(Y, "Y")
        Z2 = _as_2d(Z, "Z")
        # Z is positional on SparseGPRegression; keep a copy for rebuilds.
        z_state = {"Z": Z2.copy()}
        extra = {"kernel": kernel, "approx": approx, **kwargs}

        def _factory(x: np.ndarray, y: np.ndarray) -> Any:
            return models_mod.SparseGPRegression(x, y, z_state["Z"], **extra)

        model = _factory(X2, Y2)
        return cls(
            model,
            X2,
            Y2,
            model_factory=_factory,
            factory_kwargs={"Z": z_state["Z"], **extra},
            optimize_iters=optimize_iters,
        )

    @property
    def X(self) -> np.ndarray:
        return self._X

    @property
    def Y(self) -> np.ndarray:
        return self._Y

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Predictive mean and variance (includes observation noise)."""
        mu, var = self.model.predict(_as_2d(X, "X"))
        mu = np.asarray(mu, dtype=np.float64)
        var = np.asarray(var, dtype=np.float64)
        if mu.ndim == 1:
            mu = mu[:, None]
        if var.ndim == 1:
            var = var[:, None]
        return mu, var

    def predict_noiseless(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Latent predictive mean and variance when the façade supports it."""
        if hasattr(self.model, "predict_noiseless"):
            mu, var = self.model.predict_noiseless(_as_2d(X, "X"))
        else:
            mu, var = self.predict(X)
        mu = np.asarray(mu, dtype=np.float64)
        var = np.asarray(var, dtype=np.float64)
        if mu.ndim == 1:
            mu = mu[:, None]
        if var.ndim == 1:
            var = var[:, None]
        return mu, var

    def set_data(self, X: np.ndarray, Y: np.ndarray) -> None:
        """Replace training data; rebuild the façade model."""
        X2 = _as_2d(X, "X")
        Y2 = _as_2d(Y, "Y")
        if X2.shape[0] != Y2.shape[0]:
            raise ValueError(
                f"X and Y row counts differ: {X2.shape[0]} vs {Y2.shape[0]}"
            )
        hyper: dict[str, Any] = {}
        if hasattr(self.model, "param_paths") and hasattr(self.model, "get_by_path"):
            try:
                for path in self.model.param_paths():
                    hyper[path] = self.model.get_by_path(path)
            except Exception:
                hyper = {}
        self._X = X2
        self._Y = Y2
        self.model = self._model_factory(X2, Y2)
        if hyper and hasattr(self.model, "set_by_path"):
            for path, value in hyper.items():
                try:
                    self.model.set_by_path(path, value)
                except Exception:
                    continue

    def optimize(self, verbose: bool = False) -> None:
        """Optimise model hyperparameters (SCG via the façade)."""
        iters = self._optimize_iters
        # Façade ``optimize`` takes iters=; ignore verbose for C++ quiet path.
        self.model.optimize(iters=iters, messages=bool(verbose))

    def get_prediction_gradients(
        self, X: np.ndarray, *, eps: float = 1e-5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Finite-difference gradients of predictive mean and variance.

        Optional helper for Emukit acquisitions that implement
        ``evaluate_with_gradients`` when the model advertises ``IDifferentiable``.
        Not required for gradient-free EI evaluation.
        """
        X0 = _as_2d(X, "X")
        n, d = X0.shape
        dmu = np.zeros((n, d), dtype=np.float64)
        dvar = np.zeros((n, d), dtype=np.float64)
        for j in range(d):
            Xp = X0.copy()
            Xm = X0.copy()
            Xp[:, j] += eps
            Xm[:, j] -= eps
            mu_p, var_p = self.predict(Xp)
            mu_m, var_m = self.predict(Xm)
            dmu[:, j] = ((mu_p - mu_m) / (2.0 * eps)).ravel()
            dvar[:, j] = ((var_p - var_m) / (2.0 * eps)).ravel()
        return dmu, dvar
