"""GPy-style mean functions (CIP-0042 Phase 6), mirroring ``GPy.mappings``.

A mapping is a light description; the numerics live in C++ (``CMean``). Pass one
as ``mean_function=`` to ``GPRegression``, ``SparseGPRegression`` or
``GPClassification``. The model sees ``y - mu(x)`` (after bias and scale) and
predictions add ``mu(x*)`` back, as in GPy. Parameters appear under the
``mean_function.`` prefix, e.g. ``mean_function.linmap.A[0,0]``.

``a + b`` builds an :class:`Additive` mapping (same shapes); ``a.then(b)`` builds
a :class:`Compound` (``b`` after ``a``).
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np


class Mapping:
    """Base class: ``spec()`` returns the dict the C++ constructors accept."""

    input_dim: int
    output_dim: int

    def spec(self) -> dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    def __add__(self, other: "Mapping") -> "Additive":
        if not isinstance(other, Mapping):
            return NotImplemented
        return Additive(self, other)

    def then(self, other: "Mapping") -> "Compound":
        """Composition: apply ``self`` first, then ``other``."""
        return Compound(self, other)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.input_dim} -> {self.output_dim})"


def _dims(input_dim: int, output_dim: int) -> tuple[int, int]:
    if int(input_dim) < 1 or int(output_dim) < 1:
        raise ValueError("input_dim and output_dim must be positive")
    return int(input_dim), int(output_dim)


class Constant(Mapping):
    """mu(x) = value (scalar, or one value per output)."""

    def __init__(self, input_dim: int, output_dim: int, value: Any = 0.0):
        self.input_dim, self.output_dim = _dims(input_dim, output_dim)
        self.value = np.atleast_1d(np.asarray(value, dtype=float))

    def spec(self) -> dict[str, Any]:
        return {"type": "constant", "input_dim": self.input_dim,
                "output_dim": self.output_dim, "value": self.value}


class Linear(Mapping):
    """mu(x) = x A with A of shape (input_dim, output_dim); zero by default."""

    def __init__(self, input_dim: int, output_dim: int, A: Optional[Any] = None):
        self.input_dim, self.output_dim = _dims(input_dim, output_dim)
        if A is None:
            self.A = np.zeros((self.input_dim, self.output_dim))
        else:
            self.A = np.asarray(A, dtype=float).reshape(self.input_dim, self.output_dim)

    def spec(self) -> dict[str, Any]:
        return {"type": "linear", "input_dim": self.input_dim,
                "output_dim": self.output_dim, "params": self.A.ravel()}


class Identity(Mapping):
    """mu(x) = x; needs input_dim == output_dim."""

    def __init__(self, input_dim: int, output_dim: Optional[int] = None):
        if output_dim is not None and int(output_dim) != int(input_dim):
            raise ValueError(
                f"Identity needs input_dim == output_dim, got {input_dim} and {output_dim}")
        self.input_dim, self.output_dim = _dims(input_dim, input_dim)

    def spec(self) -> dict[str, Any]:
        return {"type": "identity", "input_dim": self.input_dim}


class MLP(Mapping):
    """One hidden tanh layer. Weights start N(0, 1) (a zero MLP has zero gradient)."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 3,
                 params: Optional[Any] = None):
        self.input_dim, self.output_dim = _dims(input_dim, output_dim)
        self.hidden_dim = int(hidden_dim)
        n = self.input_dim * self.hidden_dim + self.hidden_dim \
            + self.hidden_dim * self.output_dim + self.output_dim
        self.params = (np.random.randn(n) if params is None
                       else np.asarray(params, dtype=float).ravel())
        if self.params.size != n:
            raise ValueError(f"MLP expects {n} parameters, got {self.params.size}")

    def spec(self) -> dict[str, Any]:
        return {"type": "mlp", "input_dim": self.input_dim, "output_dim": self.output_dim,
                "hidden_dim": self.hidden_dim, "params": self.params}


class PiecewiseLinear(Mapping):
    """One-dimensional piecewise-linear interpolation through (breaks, values)."""

    def __init__(self, input_dim: int, output_dim: int, values: Sequence[float],
                 breaks: Sequence[float]):
        self.input_dim, self.output_dim = _dims(input_dim, output_dim)
        if self.input_dim != 1 or self.output_dim != 1:
            raise ValueError("PiecewiseLinear is one-dimensional (input_dim = output_dim = 1)")
        self.values = np.asarray(values, dtype=float).ravel()
        self.breaks = np.asarray(breaks, dtype=float).ravel()
        if self.values.size != self.breaks.size or self.values.size == 0:
            raise ValueError("values and breaks must be non-empty and the same length")

    def spec(self) -> dict[str, Any]:
        return {"type": "piecewise_linear", "values": self.values, "breaks": self.breaks}


class Kernel(Mapping):
    """mu(x) = k(x, Z) A: a kernel expansion on basis points Z; A starts at zero."""

    def __init__(self, input_dim: int, output_dim: int, Z: Any, kernel: Any):
        from . import kern as kern_mod

        self.input_dim, self.output_dim = _dims(input_dim, output_dim)
        self.Z = np.atleast_2d(np.asarray(Z, dtype=float))
        if self.Z.shape[1] != self.input_dim:
            raise ValueError(
                f"Z has {self.Z.shape[1]} columns but input_dim is {self.input_dim}")
        parts = kern_mod.normalize_kernel_arg(kernel)
        if isinstance(parts, str):
            raise TypeError("Kernel mapping needs a gpc.kern object, not a string name")
        self.kernel = parts

    def spec(self) -> dict[str, Any]:
        return {"type": "kernel", "input_dim": self.input_dim,
                "output_dim": self.output_dim, "Z": self.Z, "kernel": self.kernel}


class Additive(Mapping):
    """mu(x) = first(x) + second(x); shapes must agree."""

    def __init__(self, first: Mapping, second: Mapping):
        if (first.input_dim, first.output_dim) != (second.input_dim, second.output_dim):
            raise ValueError(
                f"Additive operands map {first.input_dim} -> {first.output_dim} and "
                f"{second.input_dim} -> {second.output_dim}")
        self.first, self.second = first, second
        self.input_dim, self.output_dim = first.input_dim, first.output_dim

    def spec(self) -> dict[str, Any]:
        return {"type": "additive", "first": self.first.spec(), "second": self.second.spec()}


class Compound(Mapping):
    """mu(x) = second(first(x))."""

    def __init__(self, first: Mapping, second: Mapping):
        if first.output_dim != second.input_dim:
            raise ValueError(
                f"Compound: first output dimension {first.output_dim} does not match "
                f"second input dimension {second.input_dim}")
        self.first, self.second = first, second
        self.input_dim, self.output_dim = first.input_dim, second.output_dim

    def spec(self) -> dict[str, Any]:
        return {"type": "compound", "first": self.first.spec(), "second": self.second.spec()}


def as_spec(mean_function: Any) -> Optional[dict[str, Any]]:
    """Normalise ``mean_function=`` (None, a Mapping, or an existing spec dict)."""
    if mean_function is None:
        return None
    if isinstance(mean_function, Mapping):
        return mean_function.spec()
    if isinstance(mean_function, dict):
        return mean_function
    raise TypeError(
        f"mean_function must be a gpc.mappings.Mapping or None, got {type(mean_function)!r}")


__all__ = ["Mapping", "Constant", "Linear", "Identity", "MLP", "PiecewiseLinear", "Kernel",
           "Additive", "Compound", "as_spec"]
