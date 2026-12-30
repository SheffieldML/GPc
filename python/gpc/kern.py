"""GPy-like kernel factories for the `gpc` façade (CIP-001D / CIP-0038).

These are thin descriptors. Compound ``+`` becomes a parts list that the C++
bindings turn into ``CCmpndKern``; product ``*`` becomes nested ``tensor``
parts (``CTensorKern``). Modelling stays in the core.

Naming layers (CIP-0014 / CIP-0038):
  - Python class: GPy constructor name (``Matern32``, ``StdPeriodic``, …)
  - Parts ``type``: GPc stream string (``matern32``, ``stdperiodic``, …)
  - Paths after build: GPy/paramz segment (``Mat32``, ``std_periodic``, …)
"""

from __future__ import annotations

from typing import Any, Sequence

import copy
import math

import numpy as np


class Kern:
    """Base for façade kernel descriptors (thin handles; maths stay in C++)."""

    active_dims: list[int] | None = None

    def with_active_dims(self, dims: Sequence[int]) -> Kern:
        """Return a shallow copy with GPy-style ``active_dims`` set."""
        out = copy.copy(self)
        out.active_dims = [int(d) for d in dims]
        return out

    def __add__(self, other: object) -> Add:
        """Return a compound kernel (``CCmpndKern`` parts list)."""
        if not isinstance(other, Kern):
            return NotImplemented
        return Add(self, other)

    def __radd__(self, other: object) -> Add:
        if not isinstance(other, Kern):
            return NotImplemented
        return Add(other, self)

    def __mul__(self, other: object) -> Prod:
        """Return a product kernel (``CTensorKern`` / GPy ``Prod``)."""
        if not isinstance(other, Kern):
            return NotImplemented
        return Prod(self, other)

    def __rmul__(self, other: object) -> Prod:
        if not isinstance(other, Kern):
            return NotImplemented
        return Prod(other, self)

    def to_parts(self) -> list[dict[str, Any]]:
        """Serialize to the parts list consumed by the C++ constructor."""
        raise NotImplementedError

    def K(
        self,
        X: Any,
        X2: Any | None = None,
    ) -> Any:
        """Evaluate the covariance matrix ``K(X)`` or ``K(X, X2)``.

        Builds a temporary ``CKern`` from ``to_parts()`` (no GP / likelihood).
        Returns a NumPy ``(n, n)`` or ``(n, n2)`` array. Honours ``active_dims``.
        """
        import numpy as np

        from ._gpc import kern_K

        Xa = np.asarray(X, dtype=float)
        if Xa.ndim == 1:
            Xa = Xa[:, None]
        X2a = None
        if X2 is not None:
            X2a = np.asarray(X2, dtype=float)
            if X2a.ndim == 1:
                X2a = X2a[:, None]
        return kern_K(self.to_parts(), Xa, X2a)

    def parameter_tree(self, X: Any | None = None) -> Any:
        """Immutable CIP-005F ``ParameterTree`` snapshot of this kernel."""
        from .core import ParameterTree

        return ParameterTree.from_kern(self, X)

    def _grad_params(self, X: Any, cov: Any, X2: Any | None = None) -> Any:
        """Gradient of ``sum(cov * K(X, X2))`` with respect to the parameters (1-D array).

        Parameter order follows ``to_parts()``. Used to check gradients against GPy;
        not a public API. ``cov`` has shape ``(n, n2)``.
        """
        import numpy as np

        from ._gpc import kern_grad_params

        def as_2d(A: Any) -> Any:
            A = np.asarray(A, dtype=float)
            return A[:, None] if A.ndim == 1 else A

        Xa = np.ascontiguousarray(as_2d(X))
        X2a = None if X2 is None else np.ascontiguousarray(as_2d(X2))
        cova = np.ascontiguousarray(np.asarray(cov, dtype=float))
        return np.ravel(kern_grad_params(self.to_parts(), Xa, X2a, cova))

    def plot(self, *args: Any, **kwargs: Any) -> Any:
        """Thin GPy-style kernel plot (requires ``gpc[plot]`` / matplotlib)."""
        from .plot import plot_kern

        return plot_kern(self, *args, **kwargs)

    def sde(self) -> tuple[Any, ...]:
        """Return continuous-time SDE matrices ``(F, L, Qc, H, Pinf, P0, dF, dQc, dPinf, dP0)``.

        Requires an ``sde_*`` kernel (or compound/product of them). Matches GPy's
        ``Kern.sde()`` return layout (CIP-004B).
        """
        from ._gpc import kern_sde

        return tuple(kern_sde(self.to_parts()))

    def _flat_sum_leaves(self) -> list[Kern]:
        """Leaves for sum flattening (``Add`` only); products stay intact."""
        return [self]

    def _flat_prod_factors(self) -> list[Kern]:
        """Factors for product flattening (``Prod`` only); sums stay intact."""
        return [self]


class Add(Kern):
    """Sum of kernels (maps to ``CCmpndKern``)."""

    def __init__(self, *items: Kern) -> None:
        """Build a flattened sum of kernel descriptors."""
        leaves: list[Kern] = []
        for item in items:
            leaves.extend(item._flat_sum_leaves())
        if len(leaves) < 2:
            raise ValueError("Add requires at least two kernel components")
        self._leaves = leaves

    def _flat_sum_leaves(self) -> list[Kern]:
        return list(self._leaves)

    def to_parts(self) -> list[dict[str, Any]]:
        """Serialize each summand (atomic or nested tensor/cmpnd)."""
        out: list[dict[str, Any]] = []
        for leaf in self._leaves:
            out.extend(leaf.to_parts())
        return out

    def __repr__(self) -> str:
        return " + ".join(repr(leaf) for leaf in self._leaves)


class Prod(Kern):
    """Product of kernels (maps to ``CTensorKern``; GPy ``Prod``).

    White noise must be summed outside the product (``k * lin + White``), not
    multiplied in — matching ``CTensorKern`` / CIP-000D.
    """

    def __init__(self, *items: Kern) -> None:
        """Build a flattened product of kernel descriptors."""
        factors: list[Kern] = []
        for item in items:
            factors.extend(item._flat_prod_factors())
        if len(factors) < 2:
            raise ValueError("Prod requires at least two kernel factors")
        self._factors = factors

    def _flat_prod_factors(self) -> list[Kern]:
        return list(self._factors)

    def _factor_part(self, factor: Kern) -> dict[str, Any]:
        parts = factor.to_parts()
        if isinstance(factor, Add):
            return {"type": "cmpnd", "parts": parts}
        if len(parts) != 1:
            raise ValueError(
                "Prod factors must serialize to one part dict "
                f"(got {len(parts)} from {type(factor).__name__})"
            )
        return parts[0]

    def to_parts(self) -> list[dict[str, Any]]:
        """One nested ``tensor`` part for the C++ binding."""
        return [
            {
                "type": "tensor",
                "parts": [self._factor_part(f) for f in self._factors],
            }
        ]

    def __repr__(self) -> str:
        return " * ".join(repr(f) for f in self._factors)


class _Atomic(Kern):
    _type: str = ""
    _ard_type: str | None = None

    def __init__(
        self,
        input_dim: int,
        *,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
        **params: float,
    ) -> None:
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        self.input_dim = int(input_dim)
        self.ARD = bool(ARD)
        if self.ARD and self._ard_type is None:
            raise ValueError(f"{type(self).__name__} does not support ARD=True")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )
        self.params = {k: float(v) for k, v in params.items()}

    def _stream_type(self) -> str:
        if self.ARD:
            assert self._ard_type is not None
            return self._ard_type
        return self._type

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": self._stream_type(),
            "input_dim": self.input_dim,
            "ARD": self.ARD,
        }
        part.update(self.params)
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        extras = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        ard = ", ARD=True" if self.ARD else ""
        dims = (
            f", active_dims={self.active_dims!r}"
            if self.active_dims is not None
            else ""
        )
        if extras:
            return f"{type(self).__name__}({self.input_dim}, {extras}{ard}{dims})"
        return f"{type(self).__name__}({self.input_dim}{ard}{dims})"


class RBF(_Atomic):
    """Isotropic RBF / squared-exponential (inverseWidth storage; lengthscale paths)."""

    _type = "rbf"
    _ard_type = "rbfard"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create an RBF kernel descriptor.

        Parameters
        ----------
        input_dim
            Input dimension.
        variance, lengthscale
            GPy-natural units (CIP-0014 paths ``rbf.variance``, ``rbf.lengthscale``).
        ARD
            If True, use ``rbfard`` (per-dimension input scales).
        """
        super().__init__(
            input_dim,
            ARD=ARD,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


class ExpQuad(_Atomic):
    """GPy ExpQuad / EQ lengthscale-first squared exponential (CIP-0024)."""

    _type = "eq"
    _ard_type = None

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create an ExpQuad descriptor (paths under ``ExpQuad.*``)."""
        if ARD:
            raise ValueError("ExpQuad ARD is not available; use RBF(..., ARD=True)")
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


EQ = ExpQuad


class White(_Atomic):
    """White noise kernel (often used for observation noise in compounds)."""

    _type = "white"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a White kernel descriptor (``white.variance``)."""
        super().__init__(input_dim, variance=variance, active_dims=active_dims)


class Bias(_Atomic):
    """Constant bias kernel."""

    _type = "bias"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Bias kernel descriptor (``bias.variance``)."""
        super().__init__(input_dim, variance=variance, active_dims=active_dims)


class MLP(_Atomic):
    """Williams infinite-MLP (arcsin) covariance, ``(2/pi)*variance*asin(...)`` as in GPy."""

    _type = "mlp"
    _ard_type = "mlpard"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        weight_variance: float = 1.0,
        bias_variance: float = 1.0,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create an MLP kernel descriptor (``mlp.*`` paths / aliases).

        Defaults match GPy: ``variance=weight_variance=bias_variance=1``.
        Large-magnitude inputs need an explicit ``weight_variance`` (e.g.
        ``1/Var(X)``) or standardised ``X`` — see ``mlp_olympic.ipynb``.
        """
        super().__init__(
            input_dim,
            ARD=ARD,
            variance=variance,
            weight_variance=weight_variance,
            bias_variance=bias_variance,
            active_dims=active_dims,
        )


class ReLU(_Atomic):
    """ReLU covariance (CIP-0043): the Cho-Saul arc-cosine kernel of order 1 in the MLP parameterisation.

    The parameters are those of :class:`MLP` (``variance``, ``weight_variance``,
    ``bias_variance``, optional ARD input scales). ``ReLU(d)`` with all three
    variances 1 equals ``0.5 * ArcCosine(d, order=1)`` on the augmented input.
    The weight scale is absorbed by ``variance`` (a flat direction of the
    parameterisation), so there is no ``mlp_init='scaled'`` analogue.
    """

    _type = "relu"
    _ard_type = "reluard"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        weight_variance: float = 1.0,
        bias_variance: float = 1.0,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a ReLU kernel descriptor (``relu.*`` paths)."""
        super().__init__(
            input_dim,
            ARD=ARD,
            variance=variance,
            weight_variance=weight_variance,
            bias_variance=bias_variance,
            active_dims=active_dims,
        )


class ArcCosine(_Atomic):
    """Cho–Saul arc-cosine kernel (order 0 or 1)."""

    _type = "arccos"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        order: int = 0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create an ArcCosine kernel descriptor (``arccos.variance``; order 0|1)."""
        if int(order) not in (0, 1):
            raise ValueError("ArcCosine order must be 0 or 1")
        super().__init__(input_dim, variance=variance, active_dims=active_dims)
        self.params["order"] = float(int(order))


class Matern32(_Atomic):
    """Matérn 3/2 (GPy ``Matern32``; path segment ``Mat32``)."""

    _type = "matern32"
    _ard_type = "matern32ard"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Matérn 3/2 descriptor."""
        super().__init__(
            input_dim,
            ARD=ARD,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


Mat32 = Matern32


class Matern52(_Atomic):
    """Matérn 5/2 (GPy ``Matern52``; path segment ``Mat52``)."""

    _type = "matern52"
    _ard_type = "matern52ard"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Matérn 5/2 descriptor."""
        super().__init__(
            input_dim,
            ARD=ARD,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


Mat52 = Matern52


class Exponential(_Atomic):
    """Exponential / Ornstein–Uhlenbeck (GPy ``Exponential``; ``OU`` is an alias)."""

    _type = "exp"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create an Exponential descriptor (paths ``Exponential.*``)."""
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


OU = Exponential


class RatQuad(_Atomic):
    """Rational quadratic ``variance*(1 + r**2/2)**-power``, ``r = |x-x'|/lengthscale`` (GPy ``RatQuad``)."""

    _type = "ratquad"
    _ard_type = "ratquadard"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        power: float = 2.0,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a RatQuad descriptor."""
        super().__init__(
            input_dim,
            ARD=ARD,
            variance=variance,
            lengthscale=lengthscale,
            power=power,
            active_dims=active_dims,
        )


class StdPeriodic(_Atomic):
    """Standard periodic (GPy ``StdPeriodic``; path segment ``std_periodic``)."""

    _type = "stdperiodic"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        period: float = 1.0,
        lengthscale: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a StdPeriodic descriptor."""
        super().__init__(
            input_dim,
            variance=variance,
            period=period,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


# --- CIP-004B: GPy sde_* state-space kernel wrappers ---------------------------------


def _require_1d_time(name: str, input_dim: int) -> None:
    if int(input_dim) != 1:
        raise ValueError(f"{name} requires input_dim == 1")


class sde_RBF(_Atomic):
    """Spectral / Padé SDE approximation of RBF (GPy ``sde_RBF``; CIP-004B)."""

    _type = "sde_rbf"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        approx_order: int = 6,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        _require_1d_time("sde_RBF", input_dim)
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            approx_order=float(approx_order),
            active_dims=active_dims,
        )


class sde_Exponential(_Atomic):
    """Exact Markov SDE for the exponential / OU kernel (GPy ``sde_Exponential``)."""

    _type = "sde_exp"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        _require_1d_time("sde_Exponential", input_dim)
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


sde_OU = sde_Exponential


class sde_Matern32(_Atomic):
    """Exact Markov SDE for Matérn 3/2 (GPy ``sde_Matern32``)."""

    _type = "sde_matern32"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        _require_1d_time("sde_Matern32", input_dim)
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


class sde_Matern52(_Atomic):
    """Exact Markov SDE for Matérn 5/2 (GPy ``sde_Matern52``)."""

    _type = "sde_matern52"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        _require_1d_time("sde_Matern52", input_dim)
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


class sde_RatQuad(_Atomic):
    """Rational quadratic SDE stub (GPy ``sde_RatQuad``; ``sde()`` raises NotImplemented)."""

    _type = "sde_ratquad"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        power: float = 2.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        _require_1d_time("sde_RatQuad", input_dim)
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            power=power,
            active_dims=active_dims,
        )


class sde_StdPeriodic(_Atomic):
    """Fourier / Bessel SDE approximation of StdPeriodic (GPy ``sde_StdPeriodic``)."""

    _type = "sde_stdperiodic"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        period: float = 1.0,
        lengthscale: float = 1.0,
        approx_order: int = 7,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        _require_1d_time("sde_StdPeriodic", input_dim)
        super().__init__(
            input_dim,
            variance=variance,
            period=period,
            lengthscale=lengthscale,
            approx_order=float(approx_order),
            active_dims=active_dims,
        )


class sde_White(_Atomic):
    """White-noise SDE (instantaneous observation noise in state space)."""

    _type = "sde_white"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        super().__init__(input_dim, variance=variance, active_dims=active_dims)


class sde_Bias(_Atomic):
    """Constant-bias SDE (integrator with zero process noise)."""

    _type = "sde_bias"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        super().__init__(input_dim, variance=variance, active_dims=active_dims)


class sde_Brownian(_Atomic):
    """Brownian-motion SDE on a 1-D index (GPy ``sde_Brownian``)."""

    _type = "sde_brownian"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        _require_1d_time("sde_Brownian", input_dim)
        super().__init__(input_dim, variance=variance, active_dims=active_dims)


class sde_Linear(_Atomic):
    """Linear (Wiener-velocity style) SDE on a 1-D index (GPy ``sde_Linear``)."""

    _type = "sde_lin"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        t0: float = 0.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        _require_1d_time("sde_Linear", input_dim)
        super().__init__(
            input_dim,
            variance=variance,
            t0=t0,
            active_dims=active_dims,
        )


class PeriodicExponential(_Atomic):
    """Periodic exponential kernel (GPy ``PeriodicExponential``).

    Implemented as a finite spectral (cosine) basis with ``n_freq`` frequencies
    on the interval ``[lower, upper]``, following GPy's periodic.py. Requires
    ``input_dim == 1``. Parameter gradients port GPy's ``update_gradients_full``
    (CIP-004A Phase 2b).
    """

    _type = "periodicexp"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        period: float = 2.0 * math.pi,
        n_freq: int = 10,
        lower: float = 0.0,
        upper: float = 4.0 * math.pi,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a PeriodicExponential descriptor (requires ``input_dim == 1``)."""
        if int(input_dim) != 1:
            raise ValueError("PeriodicExponential requires input_dim == 1")
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            period=period,
            n_freq=n_freq,
            lower=lower,
            upper=upper,
            active_dims=active_dims,
        )


class PeriodicMatern32(_Atomic):
    """Periodic Matern 3/2 kernel (GPy ``PeriodicMatern32``).

    The same spectral construction as :class:`PeriodicExponential` (GPy
    periodic.py) with the Matern 3/2 spectral density. Requires ``input_dim == 1``.
    Parameter gradients port GPy's ``update_gradients_full`` (CIP-004A Phase 2c).
    """

    _type = "periodicmatern32"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        period: float = 2.0 * math.pi,
        n_freq: int = 10,
        lower: float = 0.0,
        upper: float = 4.0 * math.pi,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a PeriodicMatern32 descriptor (requires ``input_dim == 1``)."""
        if int(input_dim) != 1:
            raise ValueError("PeriodicMatern32 requires input_dim == 1")
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            period=period,
            n_freq=n_freq,
            lower=lower,
            upper=upper,
            active_dims=active_dims,
        )


class PeriodicMatern52(_Atomic):
    """Periodic Matern 5/2 kernel (GPy ``PeriodicMatern52``).

    The same spectral construction as :class:`PeriodicExponential` and
    :class:`PeriodicMatern32` (GPy periodic.py) with the Matern 5/2 spectral
    density; its Gram matrix couples the first three derivative bases through
    the boundary terms. Requires ``input_dim == 1``. Parameter gradients port
    GPy's ``update_gradients_full`` (CIP-004A Phase 2d).
    """

    _type = "periodicmatern52"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        period: float = 2.0 * math.pi,
        n_freq: int = 10,
        lower: float = 0.0,
        upper: float = 4.0 * math.pi,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a PeriodicMatern52 descriptor (requires ``input_dim == 1``)."""
        if int(input_dim) != 1:
            raise ValueError("PeriodicMatern52 requires input_dim == 1")
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            period=period,
            n_freq=n_freq,
            lower=lower,
            upper=upper,
            active_dims=active_dims,
        )


class AperiodicMatern32(_Atomic):
    """Aperiodic Matern 3/2 kernel (GPy ``AperiodicMatern32``).

    ``Matern32(variance, lengthscale)`` minus ``PeriodicMatern32`` with the same
    variance and lengthscale, i.e. the part of the Matern 3/2 covariance that the
    periodic basis does not explain. Requires ``input_dim == 1`` (CIP-0066 Phase 2).
    """

    _type = "aperiodicmatern32"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        period: float = 2.0 * math.pi,
        n_freq: int = 10,
        lower: float = 0.0,
        upper: float = 4.0 * math.pi,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create an AperiodicMatern32 descriptor (requires ``input_dim == 1``)."""
        if int(input_dim) != 1:
            raise ValueError("AperiodicMatern32 requires input_dim == 1")
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            period=period,
            n_freq=n_freq,
            lower=lower,
            upper=upper,
            active_dims=active_dims,
        )


class AperiodicMatern52(_Atomic):
    """Aperiodic Matern 5/2 kernel (GPy ``AperiodicMatern52``).

    ``Matern52(variance, lengthscale)`` minus ``PeriodicMatern52`` with the same
    variance and lengthscale. Requires ``input_dim == 1`` (CIP-0066 Phase 2).
    """

    _type = "aperiodicmatern52"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        period: float = 2.0 * math.pi,
        n_freq: int = 10,
        lower: float = 0.0,
        upper: float = 4.0 * math.pi,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create an AperiodicMatern52 descriptor (requires ``input_dim == 1``)."""
        if int(input_dim) != 1:
            raise ValueError("AperiodicMatern52 requires input_dim == 1")
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            period=period,
            n_freq=n_freq,
            lower=lower,
            upper=upper,
            active_dims=active_dims,
        )


class Cosine(_Atomic):
    """Cosine stationary kernel (GPy ``Cosine``)."""

    _type = "cosine"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Cosine descriptor."""
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


class Brownian(_Atomic):
    """Brownian motion on a 1-D index (GPy ``Brownian``)."""

    _type = "brownian"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Brownian descriptor (requires ``input_dim == 1``)."""
        if int(input_dim) != 1:
            raise ValueError("Brownian requires input_dim == 1")
        super().__init__(input_dim, variance=variance, active_dims=active_dims)


class WienerVelocity(_Atomic):
    """Wiener-velocity kernel on a 1-D index (GPy ``WienerVelocity``, CIP-004A).

    Same covariance as :class:`IntegratedBrownian`: for same-signed inputs
    ``k(t, t') = variance * (m**3 / 3 + |t - t'| * m**2 / 2)`` with
    ``m = min(|t|, |t'|)``; ``Kdiag = variance * |t|**3 / 3``.
    """

    _type = "wienervelocity"

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a WienerVelocity descriptor (requires ``input_dim == 1``)."""
        if int(input_dim) != 1:
            raise ValueError("WienerVelocity requires input_dim == 1")
        super().__init__(input_dim, variance=variance, active_dims=active_dims)


class Linear(_Atomic):
    """Linear kernel (GPy ``Linear``; path segment ``linear``)."""

    _type = "lin"
    _ard_type = "linard"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Linear descriptor."""
        super().__init__(
            input_dim, ARD=ARD, variance=variance, active_dims=active_dims
        )


class Poly(_Atomic):
    """Polynomial kernel ``variance*(scale*x'y + bias)**order`` (GPy ``Poly``)."""

    _type = "poly"
    _ard_type = "polyard"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        scale: float = 1.0,
        bias: float = 1.0,
        order: float = 3.0,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Poly descriptor. ``order`` is fixed: it is not optimised."""
        if not order >= 1:
            raise ValueError("The order of the polynomial has to be at least 1.")
        super().__init__(
            input_dim,
            ARD=ARD,
            variance=variance,
            scale=scale,
            bias=bias,
            order=order,
            active_dims=active_dims,
        )


class Sinc(_Atomic):
    """Sinc stationary kernel (GPy ``Sinc``; CIP-0038 Phase B)."""

    _type = "sinc"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Sinc descriptor (``K(r)=variance*sinc(2r)`` in numpy sense)."""
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            active_dims=active_dims,
        )


class ExpQuadCosine(_Atomic):
    """ExpQuad × Cosine spectral-mixture style (GPy ``ExpQuadCosine``; CIP-0038)."""

    _type = "expquadcosine"

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: float = 1.0,
        period: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create an ExpQuadCosine descriptor."""
        super().__init__(
            input_dim,
            variance=variance,
            lengthscale=lengthscale,
            period=period,
            active_dims=active_dims,
        )


class LinearFull(Kern):
    """Full-rank linear kernel K = X (W W^T + diag(kappa)) X2^T (GPy ``LinearFull``).

    ``W`` has shape ``(input_dim, rank)`` and ``kappa`` has length ``input_dim``. Both
    default to ones. Parameter order is W (row-major) followed by kappa, which is the
    order used by ``getParam`` and by the gradients returned from ``_grad_params``.
    """

    def __init__(
        self,
        input_dim: int,
        rank: int = 1,
        *,
        W: Any | None = None,
        kappa: Sequence[float] | None = None,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a LinearFull descriptor (``W`` is input_dim x rank, ``kappa`` input_dim)."""
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        if int(rank) < 1:
            raise ValueError("rank must be >= 1")
        self.input_dim = int(input_dim)
        self.rank = int(rank)
        if W is not None:
            w = np.asarray(W, dtype=float)
            if w.shape != (self.input_dim, self.rank):
                raise ValueError(
                    f"W must have shape ({self.input_dim}, {self.rank}), got {w.shape}"
                )
            self.W: list[list[float]] | None = w.tolist()
        else:
            self.W = None
        if kappa is not None:
            kap = np.asarray(kappa, dtype=float).ravel()
            if kap.shape != (self.input_dim,):
                raise ValueError(
                    f"kappa must have length {self.input_dim}, got {kap.shape[0]}"
                )
            self.kappa: list[float] | None = kap.tolist()
        else:
            self.kappa = None
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "linfull",
            "input_dim": self.input_dim,
            "rank": self.rank,
        }
        if self.W is not None:
            part["W"] = self.W
        if self.kappa is not None:
            part["kappa"] = self.kappa
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        dims = (
            f", active_dims={self.active_dims!r}"
            if self.active_dims is not None
            else ""
        )
        return f"LinearFull({self.input_dim}, rank={self.rank}{dims})"


class Spline(Kern):
    """Linear spline kernel (Wahba 1990; GPy ``Spline``), one input dimension.

    K = variance**2 * (1 + (1 + c) u u' / 16 + (c/3) (|x - x'|**3 - (u**3 + u'**3)) / 4096),
    with u = x + 8 and u' = x' + 8. ``variance`` is GPy's variance parameter ``v`` (K scales with
    v**2), and ``c`` is unconstrained. The defaults are 1.0 for both, as in GPy. Parameter order
    is ``variance`` then ``c``.
    """

    def __init__(
        self,
        input_dim: int = 1,
        variance: float = 1.0,
        c: float = 1.0,
        *,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Spline descriptor (``input_dim`` must be 1, as in GPy's formula)."""
        if int(input_dim) != 1:
            raise ValueError("Spline requires input_dim == 1")
        self.input_dim = 1
        self.variance = float(variance)
        self.c = float(c)
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "spline",
            "input_dim": self.input_dim,
            "variance": self.variance,
            "c": self.c,
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        dims = (
            f", active_dims={self.active_dims!r}"
            if self.active_dims is not None
            else ""
        )
        return f"Spline(variance={self.variance!r}, c={self.c!r}{dims})"


def _per_dimension(value: Any, n: int, name: str) -> list[float]:
    """Expand a scalar to ``n`` entries, or check that a list already has ``n`` entries."""
    arr = np.asarray(value, dtype=float).ravel()
    if arr.size == 1:
        return [float(arr[0])] * n
    if arr.size != n:
        raise ValueError(f"{name} must have {n} entries, got {arr.size}")
    return [float(v) for v in arr]


class TruncLinear(Kern):
    """Truncated linear kernel K = sum_q v_q max(0, (x_q - d_q)(x'_q - d_q)) (GPy ``TruncLinear``).

    With ``ARD=False`` there is one variance and one delta shared by all dimensions; with
    ``ARD=True`` there is one of each per input dimension. Parameter order is ``variances``
    then ``delta``, as returned by ``getParam``.
    """

    def __init__(
        self,
        input_dim: int = 1,
        variances: Any = 1.0,
        delta: Any = 0.0,
        *,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a TruncLinear descriptor (``variances`` and ``delta`` are scalars or lists)."""
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        self.input_dim = int(input_dim)
        self.ARD = bool(ARD)
        n = self.input_dim if self.ARD else 1
        self.variances = _per_dimension(variances, n, "variances")
        self.delta = _per_dimension(delta, n, "delta")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "trunclinear",
            "input_dim": self.input_dim,
            "ARD": self.ARD,
            "variances": list(self.variances),
            "delta": list(self.delta),
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return f"TruncLinear({self.input_dim}, ARD={self.ARD})"


class TruncLinear_inf(Kern):
    """Infinite-limit truncated linear kernel on a fixed interval (GPy ``TruncLinear_inf``).

    K = sum_q v_q g(x_q, x'_q), with g(a, b) = |a - b|^3/6 + a b (u - l) - (a + b)(u^2 - l^2)/2
    + (u^3 - l^3)/3 for the interval ``interval = (l, u)``. ``variances`` has one entry per
    input dimension when ``ARD=True``, otherwise one shared entry. Input gradients are
    analytic; GPy's ``gradients_X`` for this kernel fails, so they are checked against finite
    differences instead.
    """

    def __init__(
        self,
        input_dim: int,
        interval: Sequence[float],
        variances: Any = 1.0,
        *,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a TruncLinear_inf descriptor with interval ``(lower, upper)``."""
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        bounds = np.asarray(interval, dtype=float).ravel()
        if bounds.size != 2 or not bounds[1] > bounds[0]:
            raise ValueError("interval must be (lower, upper) with upper > lower")
        self.input_dim = int(input_dim)
        self.lower = float(bounds[0])
        self.upper = float(bounds[1])
        self.ARD = bool(ARD)
        n = self.input_dim if self.ARD else 1
        self.variances = _per_dimension(variances, n, "variances")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "trunclinearinf",
            "input_dim": self.input_dim,
            "lower": self.lower,
            "upper": self.upper,
            "ARD": self.ARD,
            "variances": list(self.variances),
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return (
            f"TruncLinear_inf({self.input_dim}, interval=({self.lower!r}, {self.upper!r}), "
            f"ARD={self.ARD})"
        )


class PolynomialBasisFuncKernel(Kern):
    """Polynomial basis kernel K = sum_i v_i x^i x'^i for i = 0..degree (GPy ``PolynomialBasisFuncKernel``).

    One input dimension. GPy's default is ``ARD=True``: one variance per basis function (degree + 1
    in total). With ``ARD=False`` one variance is shared by all basis functions.
    """

    def __init__(
        self,
        input_dim: int = 1,
        degree: int = 1,
        variance: Any = 1.0,
        *,
        ARD: bool = True,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a polynomial basis descriptor (``input_dim`` must be 1)."""
        if int(input_dim) != 1:
            raise ValueError("PolynomialBasisFuncKernel requires input_dim == 1")
        if int(degree) < 0:
            raise ValueError("degree must be >= 0")
        self.input_dim = 1
        self.degree = int(degree)
        self.ARD = bool(ARD)
        n = self.degree + 1 if self.ARD else 1
        self.variances = _per_dimension(variance, n, "variance")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "polybasis",
            "input_dim": 1,
            "degree": self.degree,
            "ARD": self.ARD,
            "variances": list(self.variances),
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return f"PolynomialBasisFuncKernel(degree={self.degree}, ARD={self.ARD})"


class LinearSlopeBasisFuncKernel(Kern):
    """Piecewise linear-slope basis kernel (GPy ``LinearSlopeBasisFuncKernel``).

    Basis q is ``clip(x, start_q, stop_q) - (start_q + stop_q)/2``. One input dimension.
    ``variance`` has one entry per segment when ``ARD=True``, otherwise one shared entry.
    """

    def __init__(
        self,
        input_dim: int,
        start: Sequence[float],
        stop: Sequence[float],
        variance: Any = 1.0,
        *,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a linear-slope basis descriptor (``start`` and ``stop`` have one entry per segment)."""
        if int(input_dim) != 1:
            raise ValueError("LinearSlopeBasisFuncKernel requires input_dim == 1")
        self.start = [float(v) for v in np.asarray(start, dtype=float).ravel()]
        self.stop = [float(v) for v in np.asarray(stop, dtype=float).ravel()]
        if not self.start or len(self.start) != len(self.stop):
            raise ValueError("start and stop must be non-empty and of equal length")
        self.input_dim = 1
        self.ARD = bool(ARD)
        n = len(self.start) if self.ARD else 1
        self.variances = _per_dimension(variance, n, "variance")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "linslopebasis",
            "input_dim": 1,
            "start": list(self.start),
            "stop": list(self.stop),
            "ARD": self.ARD,
            "variances": list(self.variances),
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return f"LinearSlopeBasisFuncKernel(segments={len(self.start)}, ARD={self.ARD})"


class DomainKernel(Kern):
    """Domain indicator basis kernel (GPy ``DomainKernel``).

    Basis q is 1 when ``start_q < x < stop_q`` and 0 otherwise, so K is a constant plateau
    of correlation on each domain. One input dimension; ``variance`` as for
    ``LinearSlopeBasisFuncKernel``.
    """

    def __init__(
        self,
        input_dim: int,
        start: Sequence[float],
        stop: Sequence[float],
        variance: Any = 1.0,
        *,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a domain indicator descriptor (``start`` and ``stop`` have one entry per domain)."""
        self._segments = LinearSlopeBasisFuncKernel(
            input_dim, start, stop, variance, ARD=ARD, active_dims=active_dims
        )
        self.input_dim = 1
        self.ARD = self._segments.ARD
        self.start = self._segments.start
        self.stop = self._segments.stop
        self.variances = self._segments.variances
        self.active_dims = self._segments.active_dims

    def to_parts(self) -> list[dict[str, Any]]:
        part = self._segments.to_parts()[0]
        part["type"] = "domain"
        return [part]

    def __repr__(self) -> str:
        return f"DomainKernel(domains={len(self.start)}, ARD={self.ARD})"


class ChangePointBasisFuncKernel(Kern):
    """Change-point basis kernel (GPy ``ChangePointBasisFuncKernel``).

    Basis q is -1 when ``changepoint_q > x`` and +1 otherwise; the derivative is zero. One input
    dimension; ``variance`` as for ``LinearSlopeBasisFuncKernel``.
    """

    def __init__(
        self,
        input_dim: int,
        changepoint: Sequence[float],
        variance: Any = 1.0,
        *,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a change-point basis descriptor (one entry per change point)."""
        if int(input_dim) != 1:
            raise ValueError("ChangePointBasisFuncKernel requires input_dim == 1")
        self.changepoint = [float(v) for v in np.asarray(changepoint, dtype=float).ravel()]
        if not self.changepoint:
            raise ValueError("changepoint must have at least one entry")
        self.input_dim = 1
        self.ARD = bool(ARD)
        n = len(self.changepoint) if self.ARD else 1
        self.variances = _per_dimension(variance, n, "variance")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "changepointbasis",
            "input_dim": 1,
            "changepoint": list(self.changepoint),
            "ARD": self.ARD,
            "variances": list(self.variances),
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return f"ChangePointBasisFuncKernel(changepoints={len(self.changepoint)}, ARD={self.ARD})"


class LogisticBasisFuncKernel(Kern):
    """Logistic sigmoid basis kernel (GPy ``LogisticBasisFuncKernel``).

    Basis q is ``1 / (1 + exp(-s_q (x - c_q)))`` for centre ``c_q``. The slopes ``s`` are shape
    parameters: one per centre when ``ARD_slope=True`` (the GPy default), otherwise one shared
    slope. ``variance`` has one entry per centre when ``ARD=True`` and needs ``ARD_slope=True``.
    Parameter order is ``variances`` then ``slopes``.
    """

    def __init__(
        self,
        input_dim: int,
        centers: Sequence[float],
        variance: Any = 1.0,
        slope: Any = 1.0,
        *,
        ARD: bool = False,
        ARD_slope: bool = True,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a logistic basis descriptor (``centers`` gives one basis function per centre)."""
        if int(input_dim) != 1:
            raise ValueError("LogisticBasisFuncKernel requires input_dim == 1")
        self.centers = [float(v) for v in np.asarray(centers, dtype=float).ravel()]
        if not self.centers:
            raise ValueError("centers must have at least one entry")
        self.input_dim = 1
        self.ARD = bool(ARD)
        self.ARD_slope = bool(ARD_slope)
        if self.ARD and not self.ARD_slope:
            raise ValueError("ARD=True needs ARD_slope=True (one slope per centre)")
        n_var = len(self.centers) if self.ARD else 1
        n_slope = len(self.centers) if self.ARD_slope else 1
        self.variances = _per_dimension(variance, n_var, "variance")
        self.slopes = _per_dimension(slope, n_slope, "slope")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "logisticbasis",
            "input_dim": 1,
            "centers": list(self.centers),
            "ARD": self.ARD,
            "ARD_slope": self.ARD_slope,
            "variances": list(self.variances),
            "slopes": list(self.slopes),
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return (
            f"LogisticBasisFuncKernel(centers={len(self.centers)}, ARD={self.ARD}, "
            f"ARD_slope={self.ARD_slope})"
        )


class Symmetric(Kern):
    """Symmetric kernel wrapper (GPy ``Symmetric``).

    Models a function with even (``f(x) = g(x) + g(xA)``) or odd (``f(x) = g(x) - g(xA)``)
    symmetry under a square linear transform matrix ``transform`` (``A``):

        K(x, x') = k(x, x') + s k(x, x'A) + s k(xA, x') + k(xA, x'A),

    with ``s = +1`` for ``symmetry_type="even"`` and ``s = -1`` for ``symmetry_type="odd"``.
    Parameters and their order are delegated to ``base_kernel``.
    """

    def __init__(
        self,
        base_kernel: Kern,
        transform: Any,
        symmetry_type: str = "even",
    ) -> None:
        """Create a Symmetric descriptor wrapping ``base_kernel``."""
        if not isinstance(base_kernel, Kern):
            raise TypeError("base_kernel must be a gpc.kern.Kern instance")
        if symmetry_type not in ("even", "odd"):
            raise ValueError("symmetry_type must be 'even' or 'odd'")
        T = np.asarray(transform, dtype=float)
        if T.ndim != 2 or T.shape[0] < 1 or T.shape[0] != T.shape[1]:
            raise ValueError(f"transform must be a non-empty square 2D array, got shape {T.shape}")
        self.base_kernel = base_kernel
        self.transform = T.tolist()
        self.symmetry_type = symmetry_type
        self.input_dim = int(T.shape[0])
        self.active_dims = None

    def to_parts(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "symmetric",
                "input_dim": self.input_dim,
                "base_parts": self.base_kernel.to_parts(),
                "transform": self.transform,
                "odd": self.symmetry_type == "odd",
            }
        ]

    def __repr__(self) -> str:
        return f"Symmetric({self.base_kernel!r}, symmetry_type={self.symmetry_type!r})"


class GridRBF(Kern):
    """Grid-structured RBF kernel (GPy ``GridRBF``).

    ``K(x, x') = variance**(1 / originalDimensions) * exp(-0.5 * sum_q ((x_q - x'_q)/l_q)**2)``.
    Parameter order is ``variance`` then ``lengthscales`` (1 when ``ARD=False``,
    ``input_dim`` when ``ARD=True``).
    """

    def __init__(
        self,
        input_dim: int,
        variance: float = 1.0,
        lengthscale: Any = 1.0,
        *,
        ARD: bool = False,
        active_dims: Sequence[int] | None = None,
        originalDimensions: int = 1,
    ) -> None:
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        if int(originalDimensions) < 1:
            raise ValueError("originalDimensions must be >= 1")
        self.input_dim = int(input_dim)
        self.variance = float(variance)
        self.ARD = bool(ARD)
        self.originalDimensions = int(originalDimensions)
        n = self.input_dim if self.ARD else 1
        ls_val = 1.0 if lengthscale is None else lengthscale
        self.lengthscales = _per_dimension(ls_val, n, "lengthscale")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "gridrbf",
            "input_dim": self.input_dim,
            "originalDimensions": self.originalDimensions,
            "ARD": self.ARD,
            "variance": self.variance,
            "lengthscales": list(self.lengthscales),
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return (
            f"GridRBF({self.input_dim}, variance={self.variance!r}, "
            f"originalDimensions={self.originalDimensions}, ARD={self.ARD})"
        )


class SplitKern(Kern):
    """Branching / split-time covariance (GPy ``SplitKern``).

    Inputs have an extra discrete branch column at ``index_dim`` (default ``-1``, values 0 or 1).
    Same-branch pairs use ``kernel(x, x')``; cross-branch pairs use
    ``kernel(x, Xp) * kernel(Xp, x') / kernel(Xp, Xp)``.
    """

    def __init__(
        self,
        kernel: Kern,
        Xp: Any,
        index_dim: int = -1,
    ) -> None:
        if not isinstance(kernel, Kern):
            raise TypeError("kernel must be a gpc.kern.Kern instance")
        xp = np.asarray(Xp, dtype=float).ravel()
        if xp.size != int(kernel.input_dim):
            raise ValueError(f"Xp must have {kernel.input_dim} entries, got {xp.size}")
        self.kernel = kernel
        self.Xp = [float(v) for v in xp]
        self.index_dim = int(index_dim)
        self.input_dim = int(kernel.input_dim) + 1
        self.active_dims = None

    def to_parts(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "split",
                "input_dim": self.input_dim,
                "base_parts": self.kernel.to_parts(),
                "Xp": list(self.Xp),
                "index_dim": self.index_dim,
            }
        ]

    def __repr__(self) -> str:
        return f"SplitKern({self.kernel!r}, Xp={self.Xp!r}, index_dim={self.index_dim})"


class DEtime(Kern):
    """Differential-expression / branching-time covariance (GPy ``DEtime`` / ``DiffGenomeKern``).

    Wraps ``SplitKern`` and ties the first ``idx_p`` points of branch 1 to the first
    ``idx_p`` points of branch 0 in the self-covariance matrix.
    """

    def __init__(
        self,
        kernel: Kern,
        idx_p: int,
        Xp: Any,
        index_dim: int = -1,
    ) -> None:
        if int(idx_p) < 0:
            raise ValueError("idx_p must be >= 0")
        self._split = SplitKern(kernel, Xp, index_dim=index_dim)
        self.kernel = kernel
        self.idx_p = int(idx_p)
        self.Xp = self._split.Xp
        self.index_dim = self._split.index_dim
        self.input_dim = self._split.input_dim
        self.active_dims = None

    def to_parts(self) -> list[dict[str, Any]]:
        part = self._split.to_parts()[0]
        part["type"] = "detime"
        part["idx_p"] = self.idx_p
        return [part]

    def __repr__(self) -> str:
        return f"DEtime({self.kernel!r}, idx_p={self.idx_p}, Xp={self.Xp!r}, index_dim={self.index_dim})"


DiffGenomeKern = DEtime


class Integral(Kern):
    """1D integral observation kernel (GPy ``Integral``).

    ``K(X)`` is integral-to-integral covariance ``K_xx``; ``K(X, X2)`` is integral-to-latent
    cross-covariance ``K_xf``. Parameter order: ``variances``, ``lengthscale``.
    """

    def __init__(
        self,
        input_dim: int = 1,
        variances: float = 1.0,
        lengthscale: float = 1.0,
        *,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        self.input_dim = int(input_dim)
        self.variance = float(np.asarray(variances, dtype=float).ravel()[0])
        self.lengthscale = float(np.asarray(lengthscale, dtype=float).ravel()[0])
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "integral",
            "input_dim": self.input_dim,
            "variance": self.variance,
            "lengthscale": self.lengthscale,
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return f"Integral({self.input_dim}, variances={self.variance!r}, lengthscale={self.lengthscale!r})"


class Integral_Limits(Kern):
    """1D integral kernel with explicit ``[s, t]`` limits (GPy ``Integral_Limits``).

    Columns 0 and 1 hold upper (``t``) and lower (``s``) bin limits. Parameter order:
    ``variances``, ``lengthscale``.
    """

    def __init__(
        self,
        input_dim: int = 2,
        variances: float = 1.0,
        lengthscale: float = 1.0,
        *,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        if int(input_dim) < 2:
            raise ValueError("Integral_Limits requires input_dim >= 2")
        self.input_dim = int(input_dim)
        self.variance = float(np.asarray(variances, dtype=float).ravel()[0])
        self.lengthscale = float(np.asarray(lengthscale, dtype=float).ravel()[0])
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "integrallimits",
            "input_dim": self.input_dim,
            "variance": self.variance,
            "lengthscale": self.lengthscale,
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return f"Integral_Limits({self.input_dim}, variances={self.variance!r}, lengthscale={self.lengthscale!r})"


class Multidimensional_Integral_Limits(Kern):
    """Multi-dimensional integral kernel with explicit bin limits (GPy ``Multidimensional_Integral_Limits``).

    Each pair of input columns ``(2q, 2q+1)`` holds ``(t_q, s_q)`` for dimension ``q``.
    Parameter order: ``variances``, followed by ``input_dim // 2`` ``lengthscales``.
    """

    def __init__(
        self,
        input_dim: int,
        variances: float = 1.0,
        lengthscale: Any = 1.0,
        *,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        if int(input_dim) < 2 or int(input_dim) % 2 != 0:
            raise ValueError("Multidimensional_Integral_Limits requires an even input_dim >= 2")
        self.input_dim = int(input_dim)
        self.variance = float(np.asarray(variances, dtype=float).ravel()[0])
        self.lengthscales = _per_dimension(lengthscale, self.input_dim // 2, "lengthscale")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "mdintegrallimits",
            "input_dim": self.input_dim,
            "variance": self.variance,
            "lengthscales": list(self.lengthscales),
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        return f"Multidimensional_Integral_Limits({self.input_dim}, variances={self.variance!r})"


class Coregionalize(Kern):
    """Output coregionalization B = W W^T + diag(kappa) (GPy ``Coregionalize``).

    Multiply with a spatial kernel for ICM: ``RBF(q) * Coregionalize(1, D)`` with
    matching ``active_dims``, or use ``gpc.util.multioutput.ICM``.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rank: int = 1,
        *,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Coregionalize descriptor (``input_dim`` is usually 1)."""
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        if int(output_dim) < 1:
            raise ValueError("output_dim must be >= 1")
        if int(rank) < 1:
            raise ValueError("rank must be >= 1")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.rank = int(rank)
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "coregionalize",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "rank": self.rank,
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        dims = (
            f", active_dims={self.active_dims!r}"
            if self.active_dims is not None
            else ""
        )
        return (
            f"Coregionalize({self.input_dim}, output_dim={self.output_dim}, "
            f"rank={self.rank}{dims})"
        )


class IndexWhite(Kern):
    """Per-output diagonal noise on the index column (GPc ``indexwhite`` / CIP-000D).

    Sum outside an ICM/LCM tensor — never multiply inside ``Prod``.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        variance: float | None = None,
        variances: Sequence[float] | None = None,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create an IndexWhite descriptor (``input_dim`` is usually 1)."""
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        if int(output_dim) < 1:
            raise ValueError("output_dim must be >= 1")
        if variance is not None and variances is not None:
            raise ValueError("pass only one of variance= or variances=")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.variance = float(variance) if variance is not None else None
        self.variances = (
            [float(v) for v in variances] if variances is not None else None
        )
        if self.variances is not None and len(self.variances) != self.output_dim:
            raise ValueError("variances length must equal output_dim")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "indexwhite",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
        }
        if self.variances is not None:
            part["variances"] = list(self.variances)
        elif self.variance is not None:
            part["variance"] = self.variance
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        dims = (
            f", active_dims={self.active_dims!r}"
            if self.active_dims is not None
            else ""
        )
        return f"IndexWhite({self.input_dim}, output_dim={self.output_dim}{dims})"


def _nested_covariance(covariance_matrix: Any, what: str) -> list[list[float]]:
    """Validate a square covariance given as nested lists (or any ``.tolist()`` array)."""
    rows = covariance_matrix.tolist() if hasattr(covariance_matrix, "tolist") else covariance_matrix
    rows = [[float(x) for x in row] for row in rows]
    n = len(rows)
    if n < 1 or any(len(row) != n for row in rows):
        raise ValueError(f"{what} must be a non-empty square matrix")
    return rows


class Fixed(Kern):
    """Fixed covariance on a training set (GPy ``Fixed``, CIP-004A).

    Evaluates ``K = variance * covariance_matrix`` on the training inputs the matrix
    was built for. Cross-covariances are zero, so this term only makes sense as a
    sum with other kernels fitted on that same training set. It is not allowed
    inside a tensor product.
    """

    _type = "fixed"

    def __init__(
        self,
        input_dim: int,
        covariance_matrix: Any,
        variance: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Fixed descriptor from a square covariance matrix."""
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        self.input_dim = int(input_dim)
        self.covariance_matrix = _nested_covariance(covariance_matrix, "covariance_matrix")
        self.variance = float(variance)
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": self._type,
            "input_dim": self.input_dim,
            "variance": self.variance,
            "covariance": [list(row) for row in self.covariance_matrix],
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        n = len(self.covariance_matrix)
        dims = (
            f", active_dims={self.active_dims!r}"
            if self.active_dims is not None
            else ""
        )
        return f"{type(self).__name__}({self.input_dim}, covariance {n}x{n}, variance={self.variance}{dims})"


class Precomputed(Fixed):
    """Precomputed kernel on a 1-D integer index (GPy ``Precomputed``, CIP-004A).

    ``K(x, x') = variance * covariance_matrix[idx(x), idx(x')]`` where ``idx`` reads
    the integer index from the single active column of the inputs.
    """

    _type = "precomputed"

    def __init__(
        self,
        input_dim: int,
        covariance_matrix: Any,
        variance: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a Precomputed descriptor (requires ``input_dim == 1``)."""
        if int(input_dim) != 1:
            raise ValueError("Precomputed requires input_dim == 1")
        super().__init__(
            input_dim, covariance_matrix, variance=variance, active_dims=active_dims
        )


class WhiteHeteroscedastic(Kern):
    """Heteroscedastic white noise: one nugget per training point (GPy ``WhiteHeteroscedastic``).

    ``variances`` is either a scalar (broadcast to all ``num_data`` points) or a
    list of length ``num_data``. The diagonal is nonzero only when evaluated on the
    training set (``num_data`` rows); cross-covariances are zero.
    """

    def __init__(
        self,
        input_dim: int,
        num_data: int,
        variance: float | Sequence[float] = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a WhiteHeteroscedastic descriptor."""
        if int(input_dim) < 1:
            raise ValueError("input_dim must be >= 1")
        if int(num_data) < 1:
            raise ValueError("num_data must be >= 1")
        self.input_dim = int(input_dim)
        self.num_data = int(num_data)
        if isinstance(variance, (int, float)):
            self.variances = [float(variance)] * self.num_data
        else:
            self.variances = [float(v) for v in variance]
            if len(self.variances) != self.num_data:
                raise ValueError("variance length must equal num_data")
        self.active_dims = (
            [int(d) for d in active_dims] if active_dims is not None else None
        )

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "whitehetero",
            "input_dim": self.input_dim,
            "num_data": self.num_data,
            "variances": list(self.variances),
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        dims = (
            f", active_dims={self.active_dims!r}"
            if self.active_dims is not None
            else ""
        )
        return f"WhiteHeteroscedastic({self.input_dim}, num_data={self.num_data}{dims})"


class Sim(Kern):
    """First-order latent force covariance function (SIM / GPy ``EQ_ODE1``).

    Each output ``d`` obeys ``dy_d/dt = sum_q W[d,q] u_q(t - delay[d]) - decay[d] y_d(t)``
    with zero initial conditions, driven by independent squared-exponential latent forces
    ``u_q`` with lengthscales ``lengthscale[q]``. Input must have 2 columns: ``[time, index]``,
    with ``0 <= index < output_dim`` for observed outputs and ``output_dim <= index < output_dim + rank``
    for latent forces.
    """

    def __init__(
        self,
        input_dim: int = 2,
        output_dim: int = 1,
        rank: int = 1,
        *,
        lengthscale: Sequence[float] | None = None,
        decay: Sequence[float] | None = None,
        W: Sequence[Sequence[float]] | None = None,
        delay: Sequence[float] | None = None,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a first-order latent force (SIM / EQ_ODE1) descriptor."""
        if int(input_dim) != 2:
            raise ValueError("Sim requires input_dim == 2 (time + index)")
        if int(output_dim) < 1:
            raise ValueError("output_dim must be >= 1")
        if int(rank) < 1:
            raise ValueError("rank must be >= 1")
        self.input_dim = 2
        self.output_dim = int(output_dim)
        self.rank = int(rank)
        self.lengthscale = [float(v) for v in lengthscale] if lengthscale is not None else None
        self.decay = [float(v) for v in decay] if decay is not None else None
        self.W = [[float(v) for v in row] for row in W] if W is not None else None
        self.delay = [float(v) for v in delay] if delay is not None else None
        self.active_dims = [int(d) for d in active_dims] if active_dims is not None else None

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "sim",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "rank": self.rank,
        }
        if self.lengthscale is not None:
            part["lengthscale"] = list(self.lengthscale)
        if self.decay is not None:
            part["decay"] = list(self.decay)
        if self.W is not None:
            part["W"] = [list(r) for r in self.W]
        if self.delay is not None:
            part["delay"] = list(self.delay)
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        dims = f", active_dims={self.active_dims!r}" if self.active_dims is not None else ""
        return f"Sim(output_dim={self.output_dim}, rank={self.rank}{dims})"


EQ_ODE1 = Sim


class Lfm(Kern):
    """Second-order latent force covariance function (LFM / GPy ``EQ_ODE2``).

    Each output ``d`` obeys ``y_d'' + C[d] y_d' + B[d] y_d = sum_q W[d,q] u_q(t)``
    with zero initial conditions, covering underdamped, critically damped, and overdamped
    regimes continuously across ``C^2 = 4 B``. Input must have 2 columns: ``[time, index]``.
    """

    def __init__(
        self,
        input_dim: int = 2,
        output_dim: int = 1,
        rank: int = 1,
        *,
        lengthscale: Sequence[float] | None = None,
        C: Sequence[float] | None = None,
        B: Sequence[float] | None = None,
        W: Sequence[Sequence[float]] | None = None,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        """Create a second-order latent force (LFM / EQ_ODE2) descriptor."""
        if int(input_dim) != 2:
            raise ValueError("Lfm requires input_dim == 2 (time + index)")
        if int(output_dim) < 1:
            raise ValueError("output_dim must be >= 1")
        if int(rank) < 1:
            raise ValueError("rank must be >= 1")
        self.input_dim = 2
        self.output_dim = int(output_dim)
        self.rank = int(rank)
        self.lengthscale = [float(v) for v in lengthscale] if lengthscale is not None else None
        self.C = [float(v) for v in C] if C is not None else None
        self.B = [float(v) for v in B] if B is not None else None
        self.W = [[float(v) for v in row] for row in W] if W is not None else None
        self.active_dims = [int(d) for d in active_dims] if active_dims is not None else None

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "lfm",
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "rank": self.rank,
        }
        if self.lengthscale is not None:
            part["lengthscale"] = list(self.lengthscale)
        if self.C is not None:
            part["C"] = list(self.C)
        if self.B is not None:
            part["B"] = list(self.B)
        if self.W is not None:
            part["W"] = [list(r) for r in self.W]
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]

    def __repr__(self) -> str:
        dims = f", active_dims={self.active_dims!r}" if self.active_dims is not None else ""
        return f"Lfm(output_dim={self.output_dim}, rank={self.rank}{dims})"


EQ_ODE2 = Lfm


class Conv(Kern):
    """Convolutional covariance on flattened images (CIP-0040, ``CConvKern``).

    ``k(x, x') = sum_{p,p'} w_p w_{p'} k_g(x[p], x'[p'])`` where ``x[p]`` is the
    ``p``-th patch and ``k_g`` is the patch kernel ``base``. Images are flattened
    row-major with the channel fastest (``H x W x C``); patches are the valid
    windows at ``stride``, flattened in the same ``(h, w, C)`` order.

    Parameters
    ----------
    base :
        Patch kernel: :class:`RBF`, :class:`MLP` or :class:`Linear` with
        ``input_dim == patch_h * patch_w * C``.
    image_shape :
        ``(H, W, C)``.
    patch_shape :
        ``(h, w)``.
    stride :
        Patch stride (default 1).
    weights :
        ``'learned'`` (one weight per patch position), ``'tied'`` (one shared
        weight) or ``'fixed'`` (``w = 1 / P``, no parameters).
    location :
        If given, the translation-insensitive kernel of Dutordoir et al. (2020):
        ``k(x, x') = sum_{p,p'} k_g(x[p], x'[p']) k_loc(l_p, l_p')`` with ``k_loc``
        a squared-exponential kernel (initial lengthscale ``location``, learned on
        the log scale) over patch locations scaled to ``[0, 1]^2``. It replaces
        the patch weights (``weights`` must be left at ``'learned'`` or ``'fixed'``;
        no weights are used) and needs ``inducing='patches'``, whose inducing
        variables are then (patch, location) pairs.

    Use it as ``DeepGP(X, Y, kernel=[Conv(...), 'rbf'], inducing='patches')``;
    the model's inducing variables are then patches, and
    ``model.inducing_filters()`` returns them as images. It is not accepted by
    the ``CGp``-based models (``SparseGPRegression`` and friends): use
    ``DeepGP(layers=1)``, with ``likelihood='probit'`` for classification.
    """

    def __init__(
        self,
        base: Kern,
        image_shape: Sequence[int],
        patch_shape: Sequence[int],
        stride: int = 1,
        weights: str = "learned",
        location: float | None = None,
    ) -> None:
        """Create a convolutional kernel descriptor."""
        if not isinstance(base, _Atomic):
            raise TypeError("Conv base must be an atomic kernel (RBF, MLP or Linear)")
        if base.active_dims is not None:
            raise ValueError("Conv base must not use active_dims")
        if base._type not in ("rbf", "mlp", "lin", "linear"):
            raise ValueError(
                f"Conv base must be RBF, MLP or Linear (got {type(base).__name__})"
            )
        shape = [int(v) for v in image_shape]
        pshape = [int(v) for v in patch_shape]
        if len(shape) != 3 or len(pshape) != 2:
            raise ValueError("image_shape must be (H, W, C) and patch_shape (h, w)")
        if min(shape + pshape) < 1 or int(stride) < 1:
            raise ValueError("image_shape, patch_shape and stride must be positive")
        if pshape[0] > shape[0] or pshape[1] > shape[1]:
            raise ValueError("patch_shape must fit inside image_shape")
        if weights not in ("learned", "tied", "fixed"):
            raise ValueError("weights must be 'learned', 'tied' or 'fixed'")
        if location is not None:
            if not float(location) > 0.0:
                raise ValueError("location lengthscale must be positive")
            if weights == "tied":
                raise ValueError("location replaces the patch weights; use weights='fixed'")
            weights = "fixed"
            location = float(location)
        q = pshape[0] * pshape[1] * shape[2]
        if base.input_dim != q:
            raise ValueError(
                f"base.input_dim is {base.input_dim} but a patch has "
                f"h*w*C = {q} entries"
            )
        self.base = base
        self.image_shape = tuple(shape)
        self.patch_shape = tuple(pshape)
        self.stride = int(stride)
        self.weights = weights
        self.location = location
        self.input_dim = shape[0] * shape[1] * shape[2]

    @property
    def num_patches(self) -> int:
        """Number of patch positions ``P``."""
        H, W, _ = self.image_shape
        h, w = self.patch_shape
        return ((H - h) // self.stride + 1) * ((W - w) // self.stride + 1)

    def to_parts(self) -> list[dict[str, Any]]:
        """One ``conv`` part (consumed by ``DeepGP`` and ``Conv.K``)."""
        part: dict[str, Any] = {
            "type": "conv",
            "input_dim": self.input_dim,
            "image_shape": list(self.image_shape),
            "patch_shape": list(self.patch_shape),
            "stride": self.stride,
            "weights": self.weights,
            "patch": self.base.to_parts()[0],
        }
        if self.location is not None:
            part["location_lengthscale"] = self.location
        return [part]

    def K(self, X: Any, X2: Any | None = None) -> Any:
        """Evaluate the convolutional covariance ``K(X)`` or ``K(X, X2)``."""
        import numpy as np

        from ._gpc import conv_kern_K

        Xa = np.ascontiguousarray(X, dtype=float)
        X2a = None if X2 is None else np.ascontiguousarray(X2, dtype=float)
        return conv_kern_K(self.to_parts()[0], Xa, X2a)

    def __repr__(self) -> str:
        return (
            f"Conv({self.base!r}, image_shape={self.image_shape}, "
            f"patch_shape={self.patch_shape}, stride={self.stride}, "
            f"weights={self.weights!r}, location={self.location!r})"
        )


def normalize_kernel_arg(kernel: object) -> str | list[dict[str, Any]]:
    """Return a string name or a parts list for the C++ constructor."""
    if isinstance(kernel, str):
        return kernel
    if isinstance(kernel, Conv) or (
        isinstance(kernel, Sequence)
        and not isinstance(kernel, (str, bytes))
        and any(isinstance(p, dict) and p.get("type") == "conv" for p in kernel)
    ):
        raise NotImplementedError(
            "Conv kernels are supported by DeepGP only (use DeepGP(layers=1, "
            "kernel=Conv(...), inducing='patches'); add likelihood='probit' for "
            "classification)"
        )
    if isinstance(kernel, Kern):
        return kernel.to_parts()
    if isinstance(kernel, Sequence) and not isinstance(kernel, (str, bytes)):
        items = list(kernel)
        if any(isinstance(p, Kern) for p in items):
            raise TypeError(
                "Pass compound kernels using '+' or '*' (e.g. k1 + k2), "
                "not a list of gpc.kern.Kern objects"
            )
        if not all(isinstance(p, dict) for p in items):
            raise TypeError(
                "A kernel parts list must contain dicts; "
                "use gpc.kern objects combined with '+' or '*'"
            )
        return items  # type: ignore[return-value]
    raise TypeError(
        "kernel must be a string name, a gpc.kern.Kern, or a parts list; "
        f"got {type(kernel)!r}"
    )


class DiffKern(Kern):
    """Partial-derivative wrapper kernel (GPy ``DiffKern``).

    Computes ``d^2 k(x, x') / (dx_d dx'_d)`` where ``d = dimension``.
    """

    def __init__(self, base_kern: Kern, dimension: int) -> None:
        if not isinstance(base_kern, Kern):
            raise TypeError("DiffKern requires a gpc.kern.Kern base_kern")
        dim = int(dimension)
        if dim < 0 or dim >= base_kern.input_dim:
            raise ValueError("DiffKern dimension must be in [0, base_kern.input_dim)")
        self.base_kern = base_kern
        self.dimension = dim
        self.input_dim = base_kern.input_dim

    def to_parts(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "diff",
                "input_dim": self.input_dim,
                "dimension": self.dimension,
                "base_kern": self.base_kern.to_parts(),
            }
        ]

    def __repr__(self) -> str:
        return f"DiffKern(base_kern={self.base_kern!r}, dimension={self.dimension})"


class IndependentOutputs(Kern):
    """Block-diagonal multi-output covariance (GPy ``IndependentOutputs``)."""

    def __init__(
        self,
        kernels: Kern | Sequence[Kern],
        index_dim: int = -1,
    ) -> None:
        if isinstance(kernels, Kern):
            self.single_kern = True
            self.kernels = [kernels]
        else:
            ks = list(kernels)
            if not ks or not all(isinstance(k, Kern) for k in ks):
                raise TypeError("IndependentOutputs requires a Kern or non-empty sequence of Kerns")
            self.single_kern = False
            self.kernels = ks
        self.index_dim = int(index_dim)
        self.input_dim = max(k.input_dim for k in self.kernels) + 1

    def to_parts(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "independ",
                "input_dim": self.input_dim,
                "single_kern": self.single_kern,
                "index_dim": self.index_dim,
                "kernels": [k.to_parts() for k in self.kernels],
            }
        ]

    def __repr__(self) -> str:
        return f"IndependentOutputs(kernels={self.kernels!r}, index_dim={self.index_dim})"


class Hierarchical(Kern):
    """Hierarchical multi-level covariance (GPy ``Hierarchical``)."""

    def __init__(self, kernels: Sequence[Kern]) -> None:
        ks = list(kernels)
        if len(ks) < 2 or not all(isinstance(k, Kern) for k in ks):
            raise ValueError("Hierarchical requires at least 2 Kern instances")
        base_d = ks[0].input_dim
        if any(k.input_dim != base_d for k in ks):
            raise ValueError("Hierarchical: all kernels must have the same input_dim")
        self.kernels = ks
        self.input_dim = base_d + len(ks) - 1

    def to_parts(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "hierarchy",
                "input_dim": self.input_dim,
                "kernels": [k.to_parts() for k in self.kernels],
            }
        ]

    def __repr__(self) -> str:
        return f"Hierarchical(kernels={self.kernels!r})"


class MultioutputKern(Kern):
    """General multi-output covariance with optional cross-covariances (GPy ``MultioutputKern``)."""

    def __init__(
        self,
        kernels: Kern | Sequence[Kern],
        cross_covariances: dict[tuple[int, int], Kern] | None = None,
        index_dim: int = -1,
    ) -> None:
        if isinstance(kernels, Kern):
            ks = [kernels]
        else:
            ks = list(kernels)
        if not ks or not all(isinstance(k, Kern) for k in ks):
            raise TypeError("MultioutputKern requires a Kern or non-empty sequence of Kerns")
        self.kernels = ks
        self.cross_covariances = dict(cross_covariances) if cross_covariances is not None else {}
        self.index_dim = int(index_dim)
        self.input_dim = max(k.input_dim for k in self.kernels) + 1

    def to_parts(self) -> list[dict[str, Any]]:
        cross_list = [
            {"i": int(i), "j": int(j), "kern": ck.to_parts()}
            for (i, j), ck in self.cross_covariances.items()
        ]
        return [
            {
                "type": "multioutput",
                "input_dim": self.input_dim,
                "index_dim": self.index_dim,
                "kernels": [k.to_parts() for k in self.kernels],
                "cross_covariances": cross_list,
            }
        ]

    def __repr__(self) -> str:
        return f"MultioutputKern(kernels={self.kernels!r}, index_dim={self.index_dim})"


class MultioutputDerivativeKern(Kern):
    """Multi-output derivative covariance (GPy ``MultioutputDerivativeKern``).

    Automatically links ``DiffKern(base, d)`` outputs to their shared ``base`` kernel
    and computes derivative cross-covariances.
    """

    def __init__(
        self,
        kernels: Kern | Sequence[Kern],
        index_dim: int = -1,
    ) -> None:
        if isinstance(kernels, Kern):
            ks = [kernels]
        else:
            ks = list(kernels)
        if not ks or not all(isinstance(k, Kern) for k in ks):
            raise TypeError("MultioutputDerivativeKern requires a Kern or non-empty sequence of Kerns")
        self.kernels = ks
        self.index_dim = int(index_dim)
        self.input_dim = max(k.input_dim for k in self.kernels) + 1

    def _compute_base_owners(self) -> list[int]:
        # Map each output kernel to the earliest output index sharing the same underlying base kernel.
        owners: list[int] = []
        bases: list[Kern] = [
            k.base_kern if isinstance(k, DiffKern) else k for k in self.kernels
        ]
        for i, b in enumerate(bases):
            owner = i
            for j in range(i):
                if bases[j] is b:
                    owner = j
                    break
            owners.append(owner)
        return owners

    def to_parts(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "multioutputderiv",
                "input_dim": self.input_dim,
                "index_dim": self.index_dim,
                "kernels": [k.to_parts() for k in self.kernels],
                "base_owners": self._compute_base_owners(),
            }
        ]

    def __repr__(self) -> str:
        return f"MultioutputDerivativeKern(kernels={self.kernels!r}, index_dim={self.index_dim})"


class ODE_UY(Kern):
    """First-order ODE covariance with Matern-3/2 driving GP (GPy ``ODE_UY``)."""

    def __init__(
        self,
        input_dim: int = 2,
        variance_U: float = 3.0,
        variance_Y: float = 1.0,
        lengthscale_U: float = 1.0,
        lengthscale_Y: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        if int(input_dim) != 2:
            raise ValueError("ODE_UY requires input_dim == 2")
        self.input_dim = 2
        self.variance_U = float(variance_U)
        self.variance_Y = float(variance_Y)
        self.lengthscale_U = float(lengthscale_U)
        self.lengthscale_Y = float(lengthscale_Y)
        self.active_dims = [int(d) for d in active_dims] if active_dims is not None else None

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "ode_uy",
            "input_dim": 2,
            "variance_Y": self.variance_Y,
            "variance_U": self.variance_U,
            "lengthscale_Y": self.lengthscale_Y,
            "lengthscale_U": self.lengthscale_U,
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]


class ODE_UYC(Kern):
    """First-order ODE covariance with Matern-3/2 + bias driving GP (GPy ``ODE_UYC``)."""

    def __init__(
        self,
        input_dim: int = 2,
        variance_U: float = 3.0,
        variance_Y: float = 1.0,
        lengthscale_U: float = 1.0,
        lengthscale_Y: float = 1.0,
        ubias: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        if int(input_dim) != 2:
            raise ValueError("ODE_UYC requires input_dim == 2")
        self.input_dim = 2
        self.variance_U = float(variance_U)
        self.variance_Y = float(variance_Y)
        self.lengthscale_U = float(lengthscale_U)
        self.lengthscale_Y = float(lengthscale_Y)
        self.ubias = float(ubias)
        self.active_dims = [int(d) for d in active_dims] if active_dims is not None else None

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "ode_uyc",
            "input_dim": 2,
            "variance_Y": self.variance_Y,
            "variance_U": self.variance_U,
            "lengthscale_Y": self.lengthscale_Y,
            "lengthscale_U": self.lengthscale_U,
            "ubias": self.ubias,
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]


class ODE_st(Kern):
    """Spatio-temporal PDE/ODE covariance (GPy ``ODE_st``)."""

    def __init__(
        self,
        input_dim: int = 3,
        a: float = 1.0,
        b: float = 1.0,
        c: float = 1.0,
        variance_Yx: float = 3.0,
        variance_Yt: float = 1.5,
        lengthscale_Yx: float = 1.5,
        lengthscale_Yt: float = 1.5,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        if int(input_dim) != 3:
            raise ValueError("ODE_st requires input_dim == 3")
        self.input_dim = 3
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.variance_Yx = float(variance_Yx)
        self.variance_Yt = float(variance_Yt)
        self.lengthscale_Yx = float(lengthscale_Yx)
        self.lengthscale_Yt = float(lengthscale_Yt)
        self.active_dims = [int(d) for d in active_dims] if active_dims is not None else None

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "ode_st",
            "input_dim": 3,
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "variance_Yt": self.variance_Yt,
            "variance_Yx": self.variance_Yx,
            "lengthscale_Yt": self.lengthscale_Yt,
            "lengthscale_Yx": self.lengthscale_Yx,
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]


class ODE_t(Kern):
    """Temporal ODE covariance (GPy ``ODE_t``)."""

    def __init__(
        self,
        input_dim: int = 2,
        a: float = 1.0,
        c: float = 1.0,
        variance_Yt: float = 3.0,
        lengthscale_Yt: float = 1.5,
        ubias: float = 1.0,
        active_dims: Sequence[int] | None = None,
    ) -> None:
        if int(input_dim) != 2:
            raise ValueError("ODE_t requires input_dim == 2")
        self.input_dim = 2
        self.a = float(a)
        self.c = float(c)
        self.variance_Yt = float(variance_Yt)
        self.lengthscale_Yt = float(lengthscale_Yt)
        self.ubias = float(ubias)
        self.active_dims = [int(d) for d in active_dims] if active_dims is not None else None

    def to_parts(self) -> list[dict[str, Any]]:
        part: dict[str, Any] = {
            "type": "ode_t",
            "input_dim": 2,
            "a": self.a,
            "c": self.c,
            "variance_Yt": self.variance_Yt,
            "lengthscale_Yt": self.lengthscale_Yt,
            "ubias": self.ubias,
        }
        if self.active_dims is not None:
            part["active_dims"] = list(self.active_dims)
        return [part]


__all__ = [
    "Kern",
    "Conv",
    "Add",
    "Prod",
    "RBF",
    "ExpQuad",
    "EQ",
    "White",
    "Bias",
    "MLP",
    "ReLU",
    "ArcCosine",
    "Matern32",
    "Mat32",
    "Matern52",
    "Mat52",
    "Exponential",
    "OU",
    "RatQuad",
    "StdPeriodic",
    "sde_RBF",
    "sde_Exponential",
    "sde_OU",
    "sde_Matern32",
    "sde_Matern52",
    "sde_RatQuad",
    "sde_StdPeriodic",
    "sde_White",
    "sde_Bias",
    "sde_Brownian",
    "sde_Linear",
    "PeriodicExponential",
    "PeriodicMatern32",
    "PeriodicMatern52",
    "AperiodicMatern32",
    "AperiodicMatern52",
    "LinearFull",
    "Spline",
    "TruncLinear",
    "TruncLinear_inf",
    "PolynomialBasisFuncKernel",
    "LinearSlopeBasisFuncKernel",
    "DomainKernel",
    "ChangePointBasisFuncKernel",
    "LogisticBasisFuncKernel",
    "Symmetric",
    "GridRBF",
    "SplitKern",
    "DEtime",
    "DiffGenomeKern",
    "Integral",
    "Integral_Limits",
    "Multidimensional_Integral_Limits",
    "DiffKern",
    "IndependentOutputs",
    "Hierarchical",
    "MultioutputKern",
    "MultioutputDerivativeKern",
    "ODE_UY",
    "ODE_UYC",
    "ODE_st",
    "ODE_t",
    "Cosine",
    "Brownian",
    "WienerVelocity",
    "Linear",
    "Poly",
    "Sinc",
    "ExpQuadCosine",
    "Coregionalize",
    "IndexWhite",
    "Fixed",
    "Precomputed",
    "WhiteHeteroscedastic",
    "Sim",
    "EQ_ODE1",
    "Lfm",
    "EQ_ODE2",
    "normalize_kernel_arg",
]
