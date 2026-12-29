"""GPy-compatible gradient check for models with an optimiser vector (CIP-0069)."""

from __future__ import annotations

from typing import Any

import numpy as np


class _CheckGradMixin:
    """Adds ``checkgrad`` to a model with ``opt_params`` and ``log_likelihood_gradient``."""

    def checkgrad(
        self: Any,
        verbose: bool = False,
        step: float = 1e-6,
        tolerance: float = 1e-3,
        df_tolerance: float = 1e-12,
    ) -> bool:
        """Compare the gradient of ``objective()`` with central differences, as GPy does.

        By default one random direction is tested. ``verbose=True`` tests every
        entry of ``opt_params()`` and prints a table. An entry passes if its ratio
        is within ``tolerance`` of one, or its difference is below ``tolerance``.
        ``df_tolerance`` only marks rows (``*``) whose change in the objective is
        too small to be reliable.

        The default tolerance is GPy's and is loose: an error of a few parts in
        ten thousand passes. Pass a smaller one, such as 1e-5, for a strict check.

        Parameters are restored afterwards, also if an evaluation raises.
        """
        x = np.array(self.opt_params(), dtype=float)
        if x.size == 0:
            print("No free parameters to check")
            return True
        gradient = -np.asarray(self.log_likelihood_gradient(), dtype=float)
        raw = _raw_snapshot(self)

        def objective(values: np.ndarray) -> float:
            self.set_opt_params(values)
            return float(self.objective())

        try:
            if not verbose:
                signs = np.sign(np.random.uniform(-1, 1, x.size)) if x.size != 2 else 1.0
                dx = step * signs * np.ones(x.size)
                df = objective(x + dx) - objective(x - dx)
                predicted = 2.0 * float(dx @ gradient)
                ratio = df / (predicted if predicted != 0.0 else 1e-32)
                both_small = abs(df) < tolerance and np.allclose(gradient, 0, atol=tolerance)
                return bool(abs(1.0 - ratio) < tolerance or both_small)
            return _check_each(
                objective, x, gradient, self.opt_param_names(), step, tolerance, df_tolerance
            )
        finally:
            self.set_opt_params(x)
            if raw is not None:
                self.set_raw_opt_params(raw)


def _raw_snapshot(model: Any) -> np.ndarray | None:
    """Bit-exact snapshot where the model has one; otherwise restore to rounding."""
    if not hasattr(model, "raw_opt_params"):
        return None
    try:
        return model.raw_opt_params()
    except Exception:  # not every inducing family has a raw form
        return None


def _check_each(objective, x, gradient, names, step, tolerance, df_tolerance) -> bool:
    width = max(len("Name"), max(len(n) for n in names)) + 2
    header = f"{'Name':<{width}} | {'Ratio':>12} | {'Difference':>12} | {'Analytical':>14} | {'Numerical':>14}"
    print(header)
    print("-" * len(header))
    passed = True
    for i, name in enumerate(names):
        e = np.zeros(x.size)
        e[i] = step
        f1, f2 = objective(x + e), objective(x - e)
        numerical = (f1 - f2) / (2.0 * step)
        ratio = numerical / gradient[i] if gradient[i] != 0.0 else float(numerical == 0.0)
        difference = abs(numerical - gradient[i])
        ok = bool(abs(1.0 - ratio) < tolerance or difference < tolerance)
        passed = passed and ok
        scale = min(abs(f1), abs(f2))
        unstable = scale > 1e-15 and abs(f1 - f2) / scale < df_tolerance
        print(
            f"{name:<{width}} | {ratio:>12.6f} | {difference:>12.3e} | {gradient[i]:>14.6e} | "
            f"{numerical:>14.6e}{'' if ok else '  FAIL'}{' *' if unstable else ''}"
        )
    return passed
