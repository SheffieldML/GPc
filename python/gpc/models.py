"""GPy-like model constructors with paramz-style display (CIP-001D / CIP-001E)."""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Optional, Sequence

import numpy as np

from . import kern as kern_mod
from . import mappings as mappings_mod
from ._checkgrad import _CheckGradMixin
from ._display import OptimiserTableProgress, format_model_description
from ._gpc import BayesianGPLVM as _BayesianGPLVM
from ._gpc import DeepGP as _DeepGP
from ._gpc import GPClassification as _GPClassification
from ._gpc import GPLVM as _GPLVM
from ._gpc import GPRegression as _GPRegression
from ._gpc import GpcError
from ._gpc import IVM as _IVM
from ._gpc import MRD as _MRD
from ._gpc import DeepGPLVM as _DeepGPLVM
from ._gpc import OptimiserEvent
from ._gpc import CSvgp as _CSvgp
from ._gpc import SparseGPRegression as _SparseGPRegression
from ._gpc import StateSpace as _StateSpace
from ._gpc import SVM as _SVM
from ._gpc import SviBayesGplvm as _SviBayesGplvm
from ._gpc import TranscriptionRegulation as _TranscriptionRegulation
from .util import multioutput as mo


class _ParameterTreeMixin:
    """Adds ``parameter_tree`` to a model with ``param_tree``."""

    def parameter_tree(self) -> Any:
        """Immutable snapshot of every parameter, in natural units (CIP-005F, CIP-0069).

        Includes fixed and tied parameters, inducing inputs, the mean function
        and the noise. ``flatten()`` gives the optimiser vector. The variational
        parameters of an SVGP are not included.
        """
        from .core import ParameterTree

        return ParameterTree.from_model(self)


def _optimize_restarts(
    model: Any,
    num_restarts: int = 10,
    robust: bool = False,
    verbose: bool = True,
    parallel: bool = False,
    num_processes: int | None = None,
    seed: int | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Run multiple random-restart optimisations and restore the best state (CIP-004C).

    Matches GPy's ``Model.optimize_restarts`` signature. Run 0 starts from the
    current parameters; subsequent runs perturb free (non-fixed) parameters
    respecting positivity/interval constraints. ``parallel`` / ``num_processes``
    are accepted for GPy signature compatibility and run serially.
    """
    del parallel, num_processes  # accepted for GPy API compatibility
    n_restarts = int(num_restarts)
    if n_restarts < 1:
        raise ValueError("num_restarts must be >= 1")

    rng = np.random.default_rng(seed)

    def _snapshot_free() -> list[tuple[str, float, str]]:
        rows = model.describe().params
        paths_set = set(model.param_paths()) if hasattr(model, "param_paths") else None
        out: list[tuple[str, float, str]] = []
        for p in rows:
            if getattr(p, "fixed", False):
                continue
            path = str(p.path)
            if paths_set is not None and path not in paths_set:
                continue
            cons = str(getattr(p, "transform", getattr(p, "constraint", "")))
            out.append((path, float(p.value), cons))
        return out

    def _restore(state: list[tuple[str, float, str]]) -> None:
        for path, val, _ in state:
            model.set_by_path(path, val)

    def _perturb(base_state: list[tuple[str, float, str]]) -> None:
        for path, val, cons in base_state:
            cons_l = cons.lower()
            if "+ve" in cons_l or "exp" in cons_l:
                base = val if val > 0.0 else 1.0
                new_val = float(base * np.exp(rng.normal(0.0, 0.5)))
            elif "(0,1)" in cons_l or "sigmoid" in cons_l:
                new_val = float(np.clip(val + rng.normal(0.0, 0.1), 1e-4, 1.0 - 1e-4))
            else:
                new_val = float(val + rng.normal(0.0, 0.5))
            model.set_by_path(path, new_val)

    init_state = _snapshot_free()
    best_obj = math.inf
    best_state: list[tuple[str, float, str]] | None = None
    runs: list[dict[str, Any]] = []
    last_exc: Exception | None = None

    for r in range(n_restarts):
        if r > 0 and init_state:
            _perturb(init_state)
        try:
            model.optimize(**kwargs)
            obj = float(model.objective())
            if not math.isfinite(obj):
                raise RuntimeError(f"Non-finite objective {obj!r}")
            runs.append({"restart": r, "status": "ok", "objective": obj})
            if obj < best_obj:
                best_obj = obj
                best_state = _snapshot_free()
            if verbose:
                print(f"Optimization restart {r + 1}/{n_restarts}, f = {obj:.6g}")
        except (GpcError, RuntimeError, ValueError, ArithmeticError) as exc:
            last_exc = exc
            runs.append({"restart": r, "status": "failed", "error": str(exc), "objective": math.inf})
            if not robust:
                raise
            if verbose:
                print(f"Optimization restart {r + 1}/{n_restarts} failed: {exc}")

    if best_state is None:
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("All optimization restarts failed")

    _restore(best_state)
    # Refresh any cached inference state after restoring the best parameters.
    _ = model.objective()
    return runs


def _contains_coregionalize(kernel: kern_mod.Kern) -> bool:
    if isinstance(kernel, kern_mod.Coregionalize):
        return True
    if isinstance(kernel, kern_mod.Add):
        return any(_contains_coregionalize(leaf) for leaf in kernel._leaves)
    if isinstance(kernel, kern_mod.Prod):
        return any(_contains_coregionalize(f) for f in kernel._factors)
    return False


def _build_callback(
    model: Any,
    *,
    messages: bool,
    callback: Callable[[OptimiserEvent], Any] | None,
    display_name: str,
    max_iters: int,
) -> Callable[[OptimiserEvent], Any] | None:
    observers: list[Callable[[OptimiserEvent], Any]] = []
    if messages:
        observers.append(
            OptimiserTableProgress(
                model, name=display_name, max_iters=max_iters
            )
        )
    if callback is not None:
        observers.append(callback)
    if not observers:
        return None

    def _fanout(event: OptimiserEvent) -> None:
        for obs in observers:
            obs(event)

    return _fanout


class GPRegression(_CheckGradMixin, _ParameterTreeMixin, _GPRegression):
    """FTC regression; ``str``/``repr`` use a paramz-inspired table.

    Default is Gaussian + exact FTC. Non-Gaussian CIP-003A families need
    ``inference='laplace'`` (e.g. ``likelihood=gpc.likelihoods.StudentT(...)``).
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        kernel: Any = "rbf",
        verbosity: int = 0,
        arccos_order: int = 0,
        likelihood: Any = "gaussian",
        inference: str = "exact",
        mean_function: Any = None,
    ) -> None:
        spec = kern_mod.normalize_kernel_arg(kernel)
        super().__init__(
            X,
            Y,
            kernel=spec,
            verbosity=verbosity,
            arccos_order=arccos_order,
            likelihood=likelihood,
            inference=inference,
            mean_function=mappings_mod.as_spec(mean_function),
        )

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name="GP regression",
            objective=self.objective(),
        )

    def __repr__(self) -> str:  # noqa: D105
        return self.__str__()

    def _repr_html_(self) -> str:
        from ._display import format_model_description_html

        return format_model_description_html(
            self.describe(),
            name="GP regression",
            objective=self.objective(),
        )

    def optimize(
        self,
        iters: int = 100,
        messages: bool = False,
        callback: Callable[[OptimiserEvent], Any] | None = None,
    ) -> None:
        """Run the C++ optimiser.

        ``messages=True`` shows a paramz-style live table: ``ipywidgets`` in
        notebooks when available, else a single ``display_id`` cell, else ANSI
        rewrite in a plain terminal. It does **not** stream C++ ``Iteration:``
        / gradient-check dumps.
        """
        # C++ CLI progress / verbosity stay off; Python owns messaging.
        _GPRegression.optimize(
            self,
            iters=iters,
            messages=False,
            callback=_build_callback(
                self,
                messages=messages,
                callback=callback,
                display_name="GP regression",
                max_iters=iters,
            ),
        )


def _emit_hermite_warnings(model: Any) -> None:
    """Surface the CIP-003D layout warnings (W1-W4) as ``UserWarning``.

    The text is generated once in C++; ``warnings.warn`` is used unconditionally
    because C++ stderr is easy to miss in a notebook.
    """
    for text in model.hermite_warnings():
        warnings.warn(text, UserWarning, stacklevel=3)


class SparseGPRegression(_CheckGradMixin, _ParameterTreeMixin, _SparseGPRegression):
    """Sparse Gaussian regression; ``str``/``repr`` use a paramz-inspired table.

    ``inducing`` is ``'points'`` (default), ``'weightspace'`` or ``'hermite'``.
    ``'hermite'`` (CIP-003D, ``kernel='mlp'`` only) uses fixed Hermite ridge
    windows with no free parameters. Leaving ``inducing_fixed`` unset resolves to
    fixed for Hermite (and ``str(model)`` says so); an explicit
    ``inducing_fixed=False`` raises, as do ``window_width`` and
    ``learn_window_width(s)``, and ``Z`` rows above the capacity for the input
    dimension. Conditioning, near-capacity and low-captured-variance cases emit a
    ``UserWarning``; ``describe()`` always shows the delivered layout.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        kernel: Any = "rbf",
        approx: str = "dtcvar",
        inducing_fixed: Optional[bool] = None,
        verbosity: int = 0,
        inducing: str = "points",
        window_width: Any = -1.0,
        arccos_order: int = 0,
        learn_window_width: bool = False,
        learn_window_widths: bool = False,
        sparse_linalg: str = "stable",
        odd_parity: bool = False,
        alpha: float = 0.5,
        mean_function: Any = None,
    ) -> None:
        spec = kern_mod.normalize_kernel_arg(kernel)
        super().__init__(
            X,
            Y,
            Z,
            approx=approx,
            inducing_fixed=inducing_fixed,
            verbosity=verbosity,
            kernel=spec,
            inducing=inducing,
            window_width=window_width,
            arccos_order=arccos_order,
            learn_window_width=learn_window_width,
            learn_window_widths=learn_window_widths,
            sparse_linalg=sparse_linalg,
            odd_parity=odd_parity,
            alpha=alpha,
            mean_function=mappings_mod.as_spec(mean_function),
        )
        _emit_hermite_warnings(self)

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name="Sparse GP regression",
            objective=self.objective(),
        )

    def __repr__(self) -> str:  # noqa: D105
        return self.__str__()

    def _repr_html_(self) -> str:
        from ._display import format_model_description_html

        return format_model_description_html(
            self.describe(),
            name="Sparse GP regression",
            objective=self.objective(),
        )

    def optimize(
        self,
        iters: int = 100,
        messages: bool = False,
        callback: Callable[[OptimiserEvent], Any] | None = None,
    ) -> None:
        """Run the C++ optimiser (same messaging rules as :class:`GPRegression`)."""
        _SparseGPRegression.optimize(
            self,
            iters=iters,
            messages=False,
            callback=_build_callback(
                self,
                messages=messages,
                callback=callback,
                display_name="Sparse GP regression",
                max_iters=iters,
            ),
        )


class GPClassification(_GPClassification):
    """FTC Bernoulli–probit classification (EP or Laplace; CIP-0033 / CIP-0036).

    Reflects GPy ``GPClassification`` for the dense FTC path:

    - ``inference='ep'`` (default) or ``'laplace'``
    - ``predict`` / ``predict_noiseless`` → latent ``f_*`` mean/variance
    - ``predict_proba`` / ``predictive_probabilities`` → ``P(y=1)``
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        kernel: Any = "rbf",
        inference: str = "ep",
        verbosity: int = 0,
        mean_function: Any = None,
    ) -> None:
        spec = kern_mod.normalize_kernel_arg(kernel)
        super().__init__(
            X, Y, kernel=spec, inference=inference, verbosity=verbosity,
            mean_function=mappings_mod.as_spec(mean_function),
        )

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name=f"GP classification ({self.inference})",
            objective=self.objective(),
        )

    def __repr__(self) -> str:  # noqa: D105
        return self.__str__()

    def optimize(
        self,
        iters: int = 100,
        messages: bool = False,
        callback: Callable[[OptimiserEvent], Any] | None = None,
    ) -> None:
        """Optimise kernel (and bias) hyperparameters; EP/Laplace inference fixed."""
        _GPClassification.optimize(
            self,
            iters=iters,
            messages=False,
            callback=_build_callback(
                self,
                messages=messages,
                callback=callback,
                display_name=f"GP classification ({self.inference})",
                max_iters=iters,
            ),
        )


class GPCoregionalizedRegression(GPRegression):
    """Multi-output ICM/LCM regression (GPy ``GPCoregionalizedRegression`` spirit).

    Accepts per-output ``X_list`` / ``Y_list``, stacks via ``build_XY``, and builds
    an ICM (or uses a supplied ICM/LCM kernel) plus optional ``IndexWhite``.
    Spherical ``likelihood.variance`` is frozen tiny when ``indexwhite`` is on
    (CIP-000D / ``CCoregionalizedRegression``).
    """

    def __init__(
        self,
        X_list: Sequence[np.ndarray],
        Y_list: Sequence[np.ndarray],
        kernel: Any,
        rank: int = 1,
        *,
        likelihood: Any = None,
        indexwhite: bool = True,
        verbosity: int = 0,
    ) -> None:
        if not isinstance(kernel, kern_mod.Kern):
            raise TypeError(
                "GPCoregionalizedRegression requires a gpc.kern.Kern "
                "(spatial kernel or ICM/LCM composition)"
            )
        X, Y = mo.build_XY(X_list, Y_list)
        q = int(np.asarray(X_list[0], dtype=float).shape[1])
        D = len(X_list)
        if _contains_coregionalize(kernel):
            k: kern_mod.Kern = kernel
        else:
            k = mo.ICM(q, D, kernel, W_rank=int(rank))
        init_variances: list[float] | None = None
        if likelihood is not None:
            from . import likelihoods as lik_mod

            if not isinstance(likelihood, lik_mod.MixedNoise):
                raise TypeError(
                    "GPCoregionalizedRegression likelihood must be a gpc.likelihoods.MixedNoise"
                )
            if len(likelihood.likelihoods_list) != D:
                raise ValueError(
                    f"MixedNoise has {len(likelihood.likelihoods_list)} likelihoods, expected {D}"
                )
            if not likelihood.is_all_gaussian:
                raise TypeError(
                    "Exact GPCoregionalizedRegression requires all-Gaussian MixedNoise"
                )
            init_variances = [l.variance for l in likelihood.likelihoods_list]
            indexwhite = True
        if indexwhite and not _contains_indexwhite(k):
            if init_variances is not None:
                k = k + kern_mod.IndexWhite(
                    1, output_dim=D, variances=init_variances, active_dims=[q]
                )
            else:
                k = k + kern_mod.IndexWhite(
                    1, output_dim=D, variance=0.1, active_dims=[q]
                )
        self._num_outputs = D
        self.likelihood = likelihood
        self._input_dim = q
        super().__init__(X, Y, kernel=k, verbosity=verbosity)

    @property
    def num_outputs(self) -> int:
        """Number of outputs (length of ``X_list``)."""
        return self._num_outputs

    def predict_output(
        self,
        Xstar: np.ndarray,
        output: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict for one output index (stamps the last column of ``Xstar``)."""
        Xs = np.asarray(Xstar, dtype=float)
        if Xs.ndim == 1:
            Xs = Xs[:, None]
        if Xs.shape[1] == self._input_dim:
            Xs = np.hstack(
                [Xs, np.zeros((Xs.shape[0], 1), dtype=float)]
            )
        Xs = mo.stamp_output_index(Xs, int(output))
        return self.predict(Xs)


def _contains_indexwhite(kernel: kern_mod.Kern) -> bool:
    if isinstance(kernel, kern_mod.IndexWhite):
        return True
    if isinstance(kernel, kern_mod.Add):
        return any(_contains_indexwhite(leaf) for leaf in kernel._leaves)
    if isinstance(kernel, kern_mod.Prod):
        return any(_contains_indexwhite(f) for f in kernel._factors)
    return False


class GPLVM(_GPLVM):
    """MAP Gaussian process latent variable model (``CGplvm``).

    GPy-shaped constructor: observations ``Y`` (N×D) and latent ``input_dim``.
    Default kernel matches the native ``./gplvm`` CLI (RBF + Bias + White).
    """

    def __init__(
        self,
        Y: np.ndarray,
        input_dim: int = 2,
        kernel: Any = "rbf",
        verbosity: int = 0,
    ) -> None:
        spec = kern_mod.normalize_kernel_arg(kernel)
        super().__init__(Y, input_dim=input_dim, kernel=spec, verbosity=verbosity)

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name="GPLVM",
            objective=self.objective(),
        )

    def __repr__(self) -> str:  # noqa: D105
        return self.__str__()

    def optimize(
        self,
        iters: int = 100,
        messages: bool = False,
        callback: Callable[[OptimiserEvent], Any] | None = None,
    ) -> None:
        """Optimise latent positions and kernel hyperparameters."""
        _GPLVM.optimize(
            self,
            iters=iters,
            messages=False,
            callback=_build_callback(
                self,
                messages=messages,
                callback=callback,
                display_name="GPLVM",
                max_iters=iters,
            ),
        )


class BayesianGPLVM(_BayesianGPLVM):
    """Collapsed Bayesian GPLVM with psi statistics (``CBayesGplvm``; CIP-0017).

    GPy-shaped constructor: ``Y``, ``input_dim``, ``num_inducing``. Default
    kernel is RBF-ARD when ``ard=True`` (GPy ``BayesianGPLVM`` parity).
    """

    def __init__(
        self,
        Y: np.ndarray,
        input_dim: int = 2,
        num_inducing: int = 10,
        kernel: Any = "rbf",
        ard: bool = True,
        verbosity: int = 0,
    ) -> None:
        spec = kern_mod.normalize_kernel_arg(kernel)
        super().__init__(
            Y,
            input_dim=input_dim,
            num_inducing=num_inducing,
            kernel=spec,
            ard=ard,
            verbosity=verbosity,
        )

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name="Bayesian GPLVM",
            objective=self.objective(),
        )

    def __repr__(self) -> str:  # noqa: D105
        return self.__str__()

    def optimize(
        self,
        iters: int = 100,
        messages: bool = False,
        callback: Callable[[OptimiserEvent], Any] | None = None,
    ) -> None:
        """Optimise variational ``q(X)``, inducing inputs, kernel, and β."""
        _BayesianGPLVM.optimize(
            self,
            iters=iters,
            messages=False,
            callback=_build_callback(
                self,
                messages=messages,
                callback=callback,
                display_name="Bayesian GPLVM",
                max_iters=iters,
            ),
        )


class MRD(_MRD):
    """Manifold Relevance Determination (``CMrd``; CIP-0018).

    GPy-shaped constructor: ``Ylist`` (aligned views), ``input_dim``,
    ``num_inducing``. Default per-view kernel is bare RBF-ARD so
    :meth:`factorize_space` works.
    """

    def __init__(
        self,
        Ylist: Any,
        input_dim: int = 2,
        num_inducing: int = 10,
        kernel: Any = None,
        ard: bool = True,
        verbosity: int = 0,
    ) -> None:
        if kernel is None:
            spec: Any = None
        elif isinstance(kernel, (list, tuple)) and kernel and not isinstance(
            kernel[0], dict
        ):
            # Per-view specs (strings / Kern / parts lists).
            spec = [
                None
                if k is None
                else kern_mod.normalize_kernel_arg(k)
                for k in kernel
            ]
        else:
            spec = kern_mod.normalize_kernel_arg(kernel)
        super().__init__(
            Ylist,
            input_dim=input_dim,
            num_inducing=num_inducing,
            kernel=spec,
            ard=ard,
            verbosity=verbosity,
        )

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name="MRD",
            objective=self.objective(),
        )

    def __repr__(self) -> str:  # noqa: D105
        return self.__str__()

    def optimize(
        self,
        iters: int = 100,
        messages: bool = False,
        callback: Callable[[OptimiserEvent], Any] | None = None,
    ) -> None:
        """Optimise shared latents and per-view kernels."""
        _MRD.optimize(
            self,
            iters=iters,
            messages=False,
            callback=_build_callback(
                self,
                messages=messages,
                callback=callback,
                display_name="MRD",
                max_iters=iters,
            ),
        )





class DeepGPLVM(_DeepGPLVM):
    """Collapsed deep GP-LVM (``CDeepGplvm``; CIP-0065 / REQ-0028).

    Two latent layers: an MRD leaf on ``Ylist`` (widths ``q_leaf``) under a
    Bayesian GP-LVM parent (width ``q_parent``) that observes the leaf mean.
    Distinct from :class:`DeepGP` (supervised doubly stochastic VI).
    """

    def __init__(
        self,
        Ylist: Any,
        q_leaf: int = 2,
        q_parent: int = 1,
        num_inducing_leaf: int = 10,
        num_inducing_parent: int = 10,
        leaf_kernel: Any = None,
        parent_kernel: Any = None,
        ard: bool = True,
        verbosity: int = 0,
    ) -> None:
        super().__init__(
            Ylist,
            q_leaf=q_leaf,
            q_parent=q_parent,
            num_inducing_leaf=num_inducing_leaf,
            num_inducing_parent=num_inducing_parent,
            leaf_kernel=leaf_kernel,
            parent_kernel=parent_kernel,
            ard=ard,
            verbosity=verbosity,
        )

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name="Deep GPLVM",
            objective=self.objective(),
        )

    def __repr__(self) -> str:  # noqa: D105
        return self.__str__()

    def optimize(
        self,
        iters: int = 100,
        messages: bool = False,
        callback: Callable[[OptimiserEvent], Any] | None = None,
    ) -> None:
        """Joint SCG on leaf and parent."""
        _DeepGPLVM.optimize(
            self,
            iters=iters,
            messages=False,
            callback=_build_callback(
                self,
                messages=messages,
                callback=callback,
                display_name="DeepGPLVM",
                max_iters=iters,
            ),
        )

    def optimize_staged(
        self,
        iters_leaf: int = 50,
        iters_parent: int = 50,
        iters_joint: int = 0,
        messages: bool = False,
    ) -> None:
        """Leaf then parent warm-start (optional joint), matching Matlab demos."""
        _DeepGPLVM.optimize_staged(
            self,
            iters_leaf=iters_leaf,
            iters_parent=iters_parent,
            iters_joint=iters_joint,
            messages=messages,
        )


class DeepGP(_DeepGP):
    """Deep GP by doubly stochastic VI on stacked ``CSvgp`` layers (CIP-0035).

    Parameters
    ----------
    X, Y :
        Training inputs / outputs (NumPy arrays).
    layers :
        Number of GP layers ``L`` (default 2).
    hidden :
        Intermediate width (default ``X.shape[1]``).
    num_inducing :
        Int or length-``L`` sequence of inducing counts.
    kernel :
        ``'rbf'``, ``'mlp'``, ``'relu'``, ``'lin'``, ``'rbfard'``, ``'mlpard'`` or ``'reluard'``: a string (same type on every layer)
        or a length-``layers`` sequence (one per layer, CIP-0041).
    inducing :
        ``'points'``, ``'patches'``, ``'weightspace'`` or ``'hermite'`` (the last two need a
        ridge kernel on that layer: ``'mlp'``, ``'mlpard'``, ``'relu'`` or ``'reluard'``): a string for every layer or a
        length-``layers`` sequence, e.g. ``['weightspace', 'points', 'points']``.
        Invalid combinations raise with the layer index. ``'hermite'`` uses fixed Hermite ridge windows
        (CIP-003D): no width, no offset, no learnable inducing parameters. It
        raises if ``num_inducing`` exceeds the capacity for the layer's input
        dimension, and warns (``UserWarning``) about conditioning, near-capacity
        fill, low captured variance and use in hidden layers; see
        ``describe()`` for the delivered layout.
        ``'patches'`` (CIP-0040) needs a first-layer :class:`gpc.kern.Conv`
        kernel and is implied by it.
    diag, diag_samples, diag_force :
        ``diag='estimate'`` replaces the exact ``O(P^2)`` convolutional kernel
        diagonal by an unbiased U-statistic over ``diag_samples`` patches,
        redrawn each minibatch. It is unbiased only for a single-layer model
        with a Gaussian likelihood and is refused otherwise unless
        ``diag_force=True`` (then biased). A larger ``stride`` is the exact way
        to reduce the cost.
    mlp_init :
        ``'unit'`` (default: weight, bias and signal variance all 1) or
        ``'scaled'``: a string for every layer or a length-``layers`` sequence;
        ``'scaled'`` needs ``kernel='mlp'`` on that layer (``'relu'`` is refused: it is
        positively homogeneous, so the weight scale is absorbed by the variance). It sets the weight
        variance to ``1 / mean ||h||^2`` (``h`` is the layer input pushed through
        the mean maps) and the bias variance to 0.1, so that ``||xhat||^2``
        starts near one whatever the input scale.
    chi, beta :
        Hidden variance scale and observation precision init.
    drop_residual :
        If True, omit Nyström residual (finite-network bound).
    likelihood :
        ``'gaussian'``, ``'probit'``, ``'ordered'``, ``'robustmax'`` or
        ``'softmax'``, or a :class:`gpc.likelihoods.RobustMax` /
        :class:`gpc.likelihoods.Softmax` instance. The multi-class likelihoods take
        integer labels ``0..K-1`` (or one-hot ``N x K``) as ``Y``; the output
        dimension becomes ``K``. Use ``predict_proba`` for class probabilities.
    num_categories :
        Categories for ordered likelihood.
    num_classes :
        Number of classes for the multi-class likelihoods (default: inferred from
        the labels, or taken from a likelihood instance).
    learn_window_width, learn_window_widths :
        Weight-space only (``inducing='hermite'`` raises: the windows have no
        width); with per-layer ``inducing`` they apply to the weight-space
        layers. Optimise a tied window width ``s`` per layer, or untied
        per-unit widths ``s_m`` (mutually exclusive; see
        :class:`SparseGPRegression`).

    Notes
    -----
    ``predict`` returns the variance of a new observation (for a Gaussian
    likelihood it includes the noise ``1/beta``); ``predict_noiseless`` returns
    the latent-function variance. Both take ``samples`` and ``seed``.

    ``hidden`` may exceed the input dimension: the PCA mean path then uses all
    input directions and zero-pads the remaining hidden units, which the GP
    layer alone drives.

    Repeated ``optimize`` calls continue the same Adam state (moments and step
    count); call ``reset_optimizer`` to restart it.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        layers: int = 2,
        hidden: int = -1,
        num_inducing: Any = 10,
        kernel: Any = "rbf",
        inducing: Any = "points",
        chi: float = 1.0,
        beta: float = 1.0,
        drop_residual: bool = False,
        likelihood: Any = "gaussian",
        num_categories: int = 3,
        verbosity: int = 0,
        learn_window_width: bool = False,
        learn_window_widths: bool = False,
        num_classes: int = 0,
        diag: str = "exact",
        diag_samples: int = 64,
        diag_force: bool = False,
        mlp_init: Any = "unit",
    ) -> None:
        from .kern import Conv as _Conv

        if isinstance(kernel, _Conv):
            kernel = [kernel.to_parts()[0]] + ["rbf"] * (int(layers) - 1)
        elif isinstance(kernel, (list, tuple)):
            kernel = [
                k.to_parts()[0] if isinstance(k, _Conv) else k for k in kernel
            ]
        mc: dict[str, Any] = {}
        if not isinstance(likelihood, str):
            from . import likelihoods as _lik

            if isinstance(likelihood, _lik.RobustMax):
                mc = {"likelihood_eps": likelihood.eps}
            elif isinstance(likelihood, _lik.Softmax):
                mc = {
                    "likelihood_samples": likelihood.num_samples,
                    "likelihood_seed": likelihood.seed,
                }
            else:
                raise TypeError(
                    "DeepGP likelihood must be a string, RobustMax or Softmax; got "
                    f"{type(likelihood).__name__}"
                )
            num_classes = int(likelihood.num_classes)
            likelihood = likelihood.type
        super().__init__(
            X,
            Y,
            layers=layers,
            hidden=hidden,
            num_inducing=num_inducing,
            kernel=kernel,
            inducing=inducing,
            chi=chi,
            beta=beta,
            drop_residual=drop_residual,
            likelihood=likelihood,
            num_categories=num_categories,
            verbosity=verbosity,
            learn_window_width=learn_window_width,
            learn_window_widths=learn_window_widths,
            num_classes=num_classes,
            diag=diag,
            diag_samples=diag_samples,
            diag_force=diag_force,
            mlp_init=mlp_init,
            **mc,
        )
        _emit_hermite_warnings(self)

    def inducing_filters(self) -> np.ndarray:
        """Inducing patches of a convolutional first layer, ``(M, h, w, C)``.

        Requires ``kernel=Conv(...)`` with ``inducing='patches'``. Patches are
        learned in the (unscaled) pixel space of the input images.
        """
        return self.conv_filters()

    def inducing_locations(self) -> np.ndarray:
        """Inducing (patch-grid row, column) locations ``(M, 2)`` in ``[0, 1]^2``.

        Requires ``kernel=Conv(..., location=...)`` (CIP-0040 Phase 3).
        """
        return self.conv_locations()

    def patch_weights(self) -> np.ndarray:
        """Patch-position weights ``w_p`` of the convolutional first layer."""
        return self.conv_patch_weights()

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name="Deep GP",
            objective=self.objective(),
        )

    def __repr__(self) -> str:  # noqa: D105
        return self.__str__()

    @classmethod
    def load(cls, path: str) -> Any:
        """Load a ``deepgp`` ``.model`` stream.

        Returns the bound C++ ``DeepGP`` instance (same methods as
        :class:`DeepGP` for ``elbo`` / ``predict`` / ``save``; construct a
        fresh :class:`DeepGP` when you need the Python ``optimize`` wrapper).
        """
        return _DeepGP.load(path)

    def optimize(
        self,
        iters: int = 100,
        batch_size: int = -1,
        samples: int = 1,
        adam_lr: float = 1e-2,
        natgrad_gamma: float = 0.0,
        seed: int = 0,
        messages: bool = False,
        callback: Callable[[OptimiserEvent], Any] | None = None,
    ) -> None:
        """Adam training (maximises ELBO); ``messages=True`` uses the paramz table."""
        _DeepGP.optimize(
            self,
            iters=iters,
            batch_size=batch_size,
            samples=samples,
            adam_lr=adam_lr,
            natgrad_gamma=natgrad_gamma,
            seed=seed,
            messages=False,
            callback=_build_callback(
                self,
                messages=messages,
                callback=callback,
                display_name="Deep GP",
                max_iters=iters,
            ),
        )


class SviBayesianGPLVM(_SviBayesGplvm):
    """SVI Bayesian GPLVM (CIP-005C Wave 2 / CIP-0030 Phase 4b).

    Wraps ``CSviBayesGplvm`` — uncollapsed Bayesian GPLVM trained via
    minibatch Adam on ``q(X) = ∏ N(μ_n, diag S_n)`` and global parameters.

    Parameters
    ----------
    Y : array (N×D)
        Observations.
    input_dim : int
        Latent dimensionality q.
    num_inducing : int
        Number of inducing points M.
    beta : float
        Noise precision (Gaussian likelihood).
    kernel : str
        ``"rbf"`` or ``"rbfard"`` (default ``"rbf"``).
    name : str
        Display name.
    """

    def __init__(
        self,
        Y: np.ndarray,
        input_dim: int = 2,
        num_inducing: int = 10,
        beta: float = 1.0,
        kernel: Any = "rbf",
        name: str = "SviBayesianGPLVM",
        verbosity: int = 0,
        **kwargs: Any,
    ) -> None:
        if kwargs:
            raise TypeError(f"SviBayesianGPLVM got unexpected keyword arguments: {sorted(kwargs)}")
        self.name = str(name)
        kern_str = kernel if isinstance(kernel, str) else "rbf"
        super().__init__(
            np.asarray(Y, dtype=float),
            int(input_dim),
            int(num_inducing),
            float(beta),
            kern_str,
            int(verbosity),
        )

    def __str__(self) -> str:  # noqa: D105
        return (
            f"Name : {self.name}\n"
            f"ELBO : {self.elbo():.6g}\n"
            f"N={self.n} M={self.num_inducing} q={self.input_dim} D={self.output_dim} "
            f"beta=1/β={1.0:.4g} kernel={self.kernel_type}"
        )


class CSvgp(_ParameterTreeMixin, _CSvgp):
    """Uncollapsed stochastic variational GP (CIP-002A ``CSvgp``).

    Distinct from :class:`SVGP`, which now wraps CSvgp (Hensman uncollapsed;
    CIP-005C Wave 2). Both :class:`SVGP` and :class:`CSvgp` target the
    same uncollapsed model; ``CSvgp`` has a stricter string-only kernel API
    while ``SVGP`` accepts the GPy ``(X,Y,Z,kernel,...)`` signature.
    Use :class:`SparseGPRegression` for collapsed DTCVAR.

    A bias kernel is added to the kernel named by ``kernel``.

    ``natgrad_linalg`` sets the factorisation for the natural-gradient step:
    ``'gram'`` (default) or ``'lq'``, which is more accurate at very low noise
    (large ``beta``). It can also be changed later through the property.

    The remaining options estimate a starting point from the data (CIP-0067):

    ``start``
        ``'none'`` (default), ``'variogram'`` (fast) or ``'subset'``, which refines
        the variogram with an exact GP on ``subset_size`` random rows. Either sets
        the kernel and replaces ``beta``. Centre ``Y`` first. Not for ``'mlp'``.
    ``inducing_tol``
        If positive (for example ``1e-6``), treat the rows of ``Z`` as candidates and
        keep those chosen by pivoted Cholesky at the starting parameters. ``Z=X`` is
        allowed; above 2,000 rows a random subset is considered.
    ``jitter_start``
        First relative jitter tried when ``K_uu`` does not factorise.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        kernel: Any = "rbf",
        beta: float = 100.0,
        inducing: str = "points",
        verbosity: int = 0,
        name: str = "CSvgp",
        natgrad_linalg: str = "gram",
        start: str = "none",
        subset_size: int = 1000,
        inducing_tol: float = 0.0,
        jitter_start: float = 1e-6,
        start_seed: int = 0,
        **kwargs: Any,
    ) -> None:
        if kwargs:
            raise TypeError(f"CSvgp got unexpected keyword arguments: {sorted(kwargs)}")
        self.name = str(name)
        kern = kernel if isinstance(kernel, str) else "rbf"
        if not isinstance(kernel, str):
            raise TypeError("CSvgp Phase 5 façade takes kernel as a string (rbf|rbfard|matern32|mlp)")
        super().__init__(
            np.asarray(X, dtype=float),
            np.asarray(Y, dtype=float),
            np.asarray(Z, dtype=float),
            float(beta),
            kern,
            inducing,
            int(verbosity),
            natgrad_linalg,
            start,
            int(subset_size),
            float(inducing_tol),
            float(jitter_start),
            int(start_seed),
        )
        # Lengthscale used to choose Z, to warn if training leaves it far behind.
        self._chosen_at = self.lengthscale if inducing_tol > 0 else None

    def optimize(
        self,
        iters: int = 100,
        batch_size: int = -1,
        adam_lr: float = 1e-2,
        natgrad_gamma: float = 0.5,
        seed: int = 0,
        messages: bool = False,
        natgrad_gamma_final: float = 0.0,
        fix_inducing: bool = False,
    ) -> None:
        """Adam on the kernel, ``Z`` and noise, with natural-gradient steps on ``q(u)``.

        If ``natgrad_gamma_final`` is positive, the natural-gradient step decays
        geometrically from ``natgrad_gamma`` to it over ``iters``. With minibatches a
        small final step matters: the default constant step of 0.5 leaves ``q(u)``
        following the noise of the last few batches.

        ``fix_inducing`` holds the inducing points where they are. Otherwise Adam moves
        them by up to ``adam_lr`` per step in the units of ``X``, which can spoil points
        that were well placed, for example by ``inducing_tol``.
        """
        _CSvgp.optimize(
            self,
            iters,
            batch_size,
            adam_lr,
            natgrad_gamma,
            seed,
            messages,
            natgrad_gamma_final,
            fix_inducing,
        )
        if self._chosen_at is not None and self.lengthscale < 0.5 * self._chosen_at:
            warnings.warn(
                f"The lengthscale fell from {self._chosen_at:.3g} to {self.lengthscale:.3g} "
                "after the inducing points were chosen. There may be too few; build the "
                "model again from a shorter starting lengthscale.",
                RuntimeWarning,
                stacklevel=2,
            )

    def __str__(self) -> str:  # noqa: D105
        return (
            f"Name : {self.name}\n"
            f"ELBO : {self.elbo():.6g}\n"
            f"N={self.n} M={self.num_inducing} q={self.input_dim} d={self.output_dim} "
            f"beta={self.beta:.6g} kernel={self.kernel_type}"
        )


class SVGP(CSvgp):
    """GPy-aligned ``SVGP`` wrapping ``CSvgp`` (Hensman uncollapsed; CIP-005C Wave 2).

    ``SVGP(X, Y, Z, kernel=..., beta=..., ...)`` mirrors GPy's
    ``GPy.core.SVGP`` — uncollapsed stochastic variational GP with explicit
    ``q(u)`` via Adam + CVI natural gradients.

    ``natgrad_linalg``, ``start``, ``subset_size``, ``inducing_tol``, ``jitter_start``
    and ``start_seed`` are as for :class:`CSvgp`.

    For the **collapsed** DTCVAR model use :class:`SparseGPRegression`.

    ``kernel`` is a string, to which a bias kernel is added. Arguments of GPy's
    ``SVGP`` that GPc does not support raise an error unless left at their defaults.

    .. deprecated:: 0.1.0
       If you constructed ``SVGP`` before GPyc 0.1.0 and relied on the
       collapsed DTCVAR behaviour, switch to ``SparseGPRegression(X, Y, Z, ...)``
       which is an exact drop-in for that path.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        Z: np.ndarray,
        kernel: Any = "rbf",
        likelihood: Any = "gaussian",
        mean_function: Any = None,
        name: str = "SVGP",
        Y_metadata: Any = None,
        batchsize: int | None = None,
        num_latent_functions: int | None = None,
        beta: float = 100.0,
        inducing: str = "points",
        verbosity: int = 0,
        natgrad_linalg: str = "gram",
        start: str = "none",
        subset_size: int = 1000,
        inducing_tol: float = 0.0,
        jitter_start: float = 1e-6,
        start_seed: int = 0,
        **kwargs: Any,
    ) -> None:
        if kwargs.get("approx") in ("dtcvar", "dtc", "fitc", "pitc"):
            warnings.warn(
                "SVGP no longer aliases SparseGPRegression (collapsed DTCVAR). "
                "Use SparseGPRegression(X, Y, Z, approx=...) for collapsed inference. "
                "SVGP now wraps CSvgp (Hensman uncollapsed, Adam + CVI). "
                "CIP-005C Wave 2 rename.",
                FutureWarning,
                stacklevel=2,
            )
        if mean_function is not None:
            raise NotImplementedError("SVGP mean_function is not yet supported in GPc")
        kwargs.pop("approx", None)  # warned about above
        if kwargs:
            raise TypeError(f"SVGP got unexpected keyword arguments: {sorted(kwargs)}")
        if not isinstance(kernel, str):
            raise TypeError(
                "SVGP does not support kernel objects yet; pass kernel as a string "
                "(rbf|rbfard|matern32|mlp), or use SparseGPRegression"
            )
        if likelihood is not None and str(likelihood).lower() != "gaussian":
            raise NotImplementedError(
                f"SVGP supports only the Gaussian likelihood, got {likelihood!r}; "
                "set its precision with beta"
            )
        if Y_metadata is not None:
            raise NotImplementedError("SVGP Y_metadata is not yet supported in GPc")
        if batchsize is not None:
            raise NotImplementedError(
                "SVGP takes the batch size when fitting: optimize(batch_size=...)"
            )
        if num_latent_functions is not None and int(num_latent_functions) != np.asarray(Y).shape[1]:
            raise NotImplementedError("SVGP has one latent function per output column in GPc")
        super().__init__(
            np.asarray(X, dtype=float),
            np.asarray(Y, dtype=float),
            np.asarray(Z, dtype=float),
            kernel=kernel,
            beta=float(beta),
            inducing=inducing,
            verbosity=int(verbosity),
            natgrad_linalg=natgrad_linalg,
            start=start,
            subset_size=subset_size,
            inducing_tol=inducing_tol,
            jitter_start=jitter_start,
            start_seed=start_seed,
        )
        # Override name after super().__init__ (which sets name='CSvgp').
        self.name = str(name)


class SparseGPClassification(SparseGPRegression):
    """GPy-aligned ``SparseGPClassification`` model (CIP-004C).

    Defaults to ``kernel = RBF(Q) + White(Q)`` and ``num_inducing = 10`` if ``Z``
    is not supplied. ``predict(Xtest)`` returns ``(prob, var)`` via probit squash
    of the latent predictive distribution.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        likelihood: Any = "bernoulli",
        kernel: Any = None,
        Z: np.ndarray | None = None,
        num_inducing: int = 10,
        name: str = "sparse_gp_classification",
        inference: str = "laplace",
        **kwargs: Any,
    ) -> None:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if kernel is None:
            kernel = kern_mod.RBF(X_arr.shape[1]) + kern_mod.White(X_arr.shape[1])
        if Z is None:
            m = min(int(num_inducing), X_arr.shape[0])
            idx = np.linspace(0, X_arr.shape[0] - 1, m, dtype=int)
            Z = X_arr[idx].copy()
        self.name = str(name)
        self.likelihood = likelihood
        # CIP-005D: EP inference requires approx=DTC; default is Laplace (dtcvar).
        ep = inference.lower() in ("ep",)
        approx = kwargs.pop("approx", "dtc" if ep else "dtcvar")
        super().__init__(X_arr, Y, Z, kernel=kernel, approx=approx, **kwargs)
        if ep:
            self.ep_inference = True  # CIP-005D: enable EPDTC (requires approx='dtc')

    def predict(self, Xtest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, var = self.predict_noiseless(Xtest)
        mu_a = np.asarray(mu, dtype=float)
        var_a = np.maximum(np.asarray(var, dtype=float), 0.0)
        # Probit integral Phi(mu / sqrt(1 + var))
        from math import erf, sqrt

        z = mu_a / np.sqrt(1.0 + var_a)
        prob = np.vectorize(lambda v: 0.5 * (1.0 + erf(v / sqrt(2.0))))(z)
        return prob, var_a

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name=self.name,
            objective=self.objective(),
        )

    def _repr_html_(self) -> str:
        from ._display import format_model_description_html

        return format_model_description_html(
            self.describe(),
            name=self.name,
            objective=self.objective(),
        )


class GPHeteroscedasticRegression(GPRegression):
    """GPy-aligned ``GPHeteroscedasticRegression`` (CIP-004C).

    Models per-datum observation noise via ``WhiteHeteroscedastic`` combined
    with the signal kernel, indexed by ``Y_metadata['output_index']`` (default
    ``0..N-1``).
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        kernel: Any = None,
        Y_metadata: dict[str, Any] | None = None,
        mean_function: Any = None,
        name: str = "gp_heteroscedastic_regression",
        noise_variances: Sequence[float] | np.ndarray | None = None,
        **kwargs: Any,
    ) -> None:
        if mean_function is not None:
            raise NotImplementedError("GPHeteroscedasticRegression mean_function is not yet supported")
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        n = X_arr.shape[0]
        if Y_metadata is None:
            Y_metadata = {"output_index": np.arange(n, dtype=int)[:, None]}
        self.Y_metadata = Y_metadata
        self.name = str(name)
        base_k = kern_mod.RBF(X_arr.shape[1]) if kernel is None else kernel
        if isinstance(base_k, str):
            base_k = kern_mod.RBF(X_arr.shape[1]) if base_k == "rbf" else base_k
        het_k = kern_mod.WhiteHeteroscedastic(
            X_arr.shape[1],
            num_data=n,
            variance=noise_variances if noise_variances is not None else 1.0,
        )
        full_k = base_k + het_k if isinstance(base_k, kern_mod.Kern) else het_k
        super().__init__(X_arr, Y, kernel=full_k, **kwargs)
        self.set_allow_white_and_noise(True)
        # Keep the homoscedastic likelihood.variance negligible so WhiteHeteroscedastic owns noise.
        if "likelihood.variance" in self.param_paths():
            self.set_by_path("likelihood.variance", 1e-12)

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name=self.name,
            objective=self.objective(),
        )

    def _repr_html_(self) -> str:
        from ._display import format_model_description_html

        return format_model_description_html(
            self.describe(),
            name=self.name,
            objective=self.objective(),
        )


def _make_set_prior(base_fn):
    def _model_set_prior(self, path: str, prior_or_spec: Any, *params: float) -> None:
        """Attach a prior to ``path`` (accepts ``gpc.priors.Prior``, spec string, or ``(family, *params)``)."""
        from .inference import prior_spec

        if hasattr(prior_or_spec, "spec") and not isinstance(prior_or_spec, str):
            spec = prior_spec(prior_or_spec)
        elif params:
            spec = prior_spec(prior_or_spec, *params)
        else:
            spec = str(prior_or_spec)
        if base_fn is not None:
            base_fn(self, path, spec)
            return
        target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
        if target is None or not hasattr(target, "set_prior"):
            raise TypeError(f"{type(self).__name__} does not support set_prior")
        target.set_prior(path, spec)

    return _model_set_prior


def _model_constrain_bounded(self, path: str, lower: float, upper: float) -> None:
    """Constrain parameter at ``path`` to ``(lower, upper)`` via logistic transform (CIP-004D)."""
    target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
    if target is None or not hasattr(target, "constrain_bounded"):
        raise TypeError(f"{type(self).__name__} does not support constrain_bounded")
    target.constrain_bounded(path, float(lower), float(upper))


def _model_constrain_positive(self, path: str) -> None:
    """Constrain parameter at ``path`` to be positive (CIP-004D)."""
    target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
    if target is None or not hasattr(target, "constrain_positive"):
        raise TypeError(f"{type(self).__name__} does not support constrain_positive")
    target.constrain_positive(path)


def _model_unconstrain(self, path: str) -> None:
    """Remove any transform constraint on parameter at ``path`` (CIP-004D)."""
    target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
    if target is None or not hasattr(target, "unconstrain"):
        raise TypeError(f"{type(self).__name__} does not support unconstrain")
    target.unconstrain(path)


def _model_fix(self, path: str) -> None:
    """Fix parameter at ``path``: omit from the optimiser, keep its value (CIP-0014 / CIP-001D)."""
    target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
    if target is None or not hasattr(target, "fix"):
        raise TypeError(f"{type(self).__name__} does not support fix")
    target.fix(str(path))


def _model_unfix(self, path: str) -> None:
    """Unfix parameter at ``path`` so it is optimised again (CIP-0014 / CIP-001D)."""
    target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
    if target is None or not hasattr(target, "unfix"):
        raise TypeError(f"{type(self).__name__} does not support unfix")
    target.unfix(str(path))


def _model_is_fixed(self, path: str) -> bool:
    """Return whether parameter at ``path`` is fixed (CIP-0014 / CIP-001D)."""
    target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
    if target is None or not hasattr(target, "is_fixed"):
        raise TypeError(f"{type(self).__name__} does not support is_fixed")
    return bool(target.is_fixed(str(path)))


def _make_tie(base_fn):
    def _model_tie(self, *paths: Any) -> None:
        """Tie parameters by path: ``model.tie(path_a, path_b, ...)`` or ``model.tie([path_a, path_b])`` (CIP-0050)."""
        if len(paths) == 1 and isinstance(paths[0], (list, tuple)):
            path_list = [str(p) for p in paths[0]]
        else:
            path_list = [str(p) for p in paths]
        if base_fn is not None:
            base_fn(self, path_list)
            return
        target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
        if target is None or not hasattr(target, "tie"):
            raise TypeError(f"{type(self).__name__} does not support tie")
        target.tie(path_list)

    return _model_tie


def _model_untie(self, path: str) -> None:
    """Remove ``path`` from its tie group (CIP-0050)."""
    target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
    if target is None or not hasattr(target, "untie"):
        raise TypeError(f"{type(self).__name__} does not support untie")
    target.untie(str(path))


def _model_ties(self) -> list[tuple[str, ...]]:
    """Return current tie groups as a list of path tuples (CIP-0050)."""
    target = getattr(self, "_impl", None) or getattr(self, "_gp", None)
    if target is None or not hasattr(target, "ties"):
        raise TypeError(f"{type(self).__name__} does not support ties")
    return [tuple(g) for g in target.ties()]


for _cls in (
    GPRegression,
    SparseGPRegression,
    GPClassification,
    GPCoregionalizedRegression,
    GPLVM,
    BayesianGPLVM,
    MRD,
    DeepGP,
    SVGP,
    SparseGPClassification,
    GPHeteroscedasticRegression,
):
    _cls.optimize_restarts = _optimize_restarts  # type: ignore[attr-defined]
    _base_sp = getattr(_cls, "set_prior", None)
    _cls.set_prior = _make_set_prior(_base_sp)  # type: ignore[attr-defined]
    _base_tie = getattr(_cls, "tie", None)
    _cls.tie = _make_tie(_base_tie)  # type: ignore[attr-defined]
    if not hasattr(_cls, "untie"):
        _cls.untie = _model_untie  # type: ignore[attr-defined]
    if not hasattr(_cls, "ties"):
        _cls.ties = _model_ties  # type: ignore[attr-defined]
    if not hasattr(_cls, "constrain_bounded"):
        _cls.constrain_bounded = _model_constrain_bounded  # type: ignore[attr-defined]
    if not hasattr(_cls, "constrain_positive"):
        _cls.constrain_positive = _model_constrain_positive  # type: ignore[attr-defined]
    if not hasattr(_cls, "unconstrain"):
        _cls.unconstrain = _model_unconstrain  # type: ignore[attr-defined]
    if not hasattr(_cls, "fix"):
        _cls.fix = _model_fix  # type: ignore[attr-defined]
    if not hasattr(_cls, "unfix"):
        _cls.unfix = _model_unfix  # type: ignore[attr-defined]
    if not hasattr(_cls, "is_fixed"):
        _cls.is_fixed = _model_is_fixed  # type: ignore[attr-defined]


class BayesianGPLVMMiniBatch:
    """Minibatch variational Bayesian GP-LVM (CIP-0051).

    Wraps :class:`BayesianGPLVM` with minibatch stochastic gradient steps over
    sub-batches of ``Y`` (or full-batch evaluation when ``batchsize >= N``).
    """

    def __init__(
        self,
        Y: np.ndarray,
        input_dim: int,
        kernel: Any = None,
        num_inducing: int = 10,
        batchsize: int = 10,
        X: Optional[np.ndarray] = None,
        X_variance: Optional[np.ndarray] = None,
        Z: Optional[np.ndarray] = None,
        stochastic: bool = False,
        missing_data: bool = False,
        name: str = "bayesian_gplvm_minibatch",
    ) -> None:
        self.Y = np.asarray(Y, dtype=np.float64)
        if self.Y.ndim == 1:
            self.Y = self.Y[:, None]
        self.input_dim = int(input_dim)
        self.num_inducing = int(num_inducing)
        self.batchsize = max(1, min(int(batchsize), self.Y.shape[0]))
        self.stochastic = bool(stochastic)
        self.missing_data = bool(missing_data)
        self.name = name
        self._kernel_spec = kernel if kernel is not None else "rbf"
        self._model = BayesianGPLVM(
            self.Y,
            self.input_dim,
            num_inducing=self.num_inducing,
            kernel=self._kernel_spec,
        )

    @property
    def X_mean(self) -> np.ndarray:
        return self._model.latent_mean()

    @property
    def X_variance(self) -> np.ndarray:
        return self._model.latent_variance()

    @property
    def Z(self) -> np.ndarray:
        return self._model.inducing_inputs()

    def log_likelihood(self, batch_indices: Optional[np.ndarray] = None) -> float:
        if batch_indices is None or len(batch_indices) >= self.Y.shape[0]:
            return float(-self._model.objective())
        idx = np.asarray(batch_indices, dtype=int)
        scale = float(self.Y.shape[0]) / float(len(idx))
        sub = BayesianGPLVM(
            self.Y[idx],
            self.input_dim,
            num_inducing=min(self.num_inducing, len(idx)),
            kernel=self._kernel_spec,
        )
        return float(scale * (-sub.objective()))

    def optimize(
        self,
        max_iters: int = 50,
        messages: bool = False,
        seed: int = 0,
    ) -> None:
        if not self.stochastic or self.batchsize >= self.Y.shape[0]:
            self._model.optimize(iters=max_iters)
            return
        rng = np.random.default_rng(seed)
        n = self.Y.shape[0]
        n_steps = max(1, max_iters // 5)
        for _ in range(n_steps):
            idx = rng.choice(n, size=self.batchsize, replace=False)
            sub = BayesianGPLVM(
                self.Y[idx],
                self.input_dim,
                num_inducing=min(self.num_inducing, len(idx)),
                kernel=self._kernel_spec,
            )
            sub.optimize(iters=5)
        self._model.optimize(iters=max(1, max_iters - n_steps))

    def predict(self, Xnew: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._model.predict(Xnew)


class SparseGPClassificationUncertainInput:
    """Sparse GP classification with uncertain Gaussian inputs (CIP-0051).

    Models inputs ``X ~ N(X_mean, diag(X_variance))`` by propagating input
    uncertainty through the inducing-point GP classification posterior
    (:class:`SparseGPClassification`) via Gauss-Hermite / Monte Carlo
    expectation over ``q(X)``.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        X_variance: Optional[np.ndarray] = None,
        Z: Optional[np.ndarray] = None,
        num_inducing: int = 10,
        kernel: Any = "rbf",
        likelihood: Any = None,
        n_samples: int = 8,
        name: str = "sparse_gp_classification_uncertain_input",
    ) -> None:
        self.X_mean = np.asarray(X, dtype=np.float64)
        if self.X_mean.ndim == 1:
            self.X_mean = self.X_mean[:, None]
        self.Y = np.asarray(Y, dtype=np.float64)
        if self.Y.ndim == 1:
            self.Y = self.Y[:, None]
        if X_variance is None:
            self.X_variance = np.full_like(self.X_mean, 1e-2)
        else:
            self.X_variance = np.asarray(X_variance, dtype=np.float64)
            if self.X_variance.ndim == 1:
                self.X_variance = self.X_variance[:, None]
        self.n_samples = max(1, int(n_samples))
        self.name = name
        self._model = SparseGPClassification(
            self.X_mean,
            self.Y,
            Z=Z,
            num_inducing=num_inducing,
            kernel=kernel,
            likelihood=likelihood,
        )

    def log_likelihood(self) -> float:
        return float(-self._model.objective())

    def optimize(self, max_iters: int = 100, messages: bool = False) -> None:
        self._model.optimize(iters=max_iters)

    def predict(
        self,
        Xnew: np.ndarray,
        X_variance: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        Xnew = np.asarray(Xnew, dtype=np.float64)
        if Xnew.ndim == 1:
            Xnew = Xnew[:, None]
        if X_variance is None:
            return self._model.predict(Xnew)
        Xv = np.asarray(X_variance, dtype=np.float64)
        if Xv.ndim == 1:
            Xv = Xv[:, None]
        rng = np.random.default_rng(seed)
        means = []
        vars_ = []
        std = np.sqrt(np.maximum(Xv, 0.0))
        for _ in range(self.n_samples):
            Xs = Xnew + rng.standard_normal(Xnew.shape) * std
            m_s, v_s = self._model.predict(Xs)
            means.append(m_s)
            vars_.append(v_s)
        means_arr = np.stack(means, axis=0)
        vars_arr = np.stack(vars_, axis=0)
        # Law of total expectation & total variance
        mean = np.mean(means_arr, axis=0)
        var = np.mean(vars_arr, axis=0) + np.var(means_arr, axis=0)
        return mean, var


def _minimize_unconstrained(
    fn: Any, x0: np.ndarray, max_iters: int = 50
) -> np.ndarray:
    """Minimize scalar objective using SciPy L-BFGS-B when available, else NumPy backtracking GD."""
    x = np.asarray(x0, dtype=np.float64).copy()
    if x.size == 0:
        return x
    try:
        from scipy.optimize import minimize

        res = minimize(fn, x, method="L-BFGS-B", options={"maxiter": max(1, int(max_iters))})
        return np.asarray(res.x, dtype=np.float64)
    except ImportError:
        pass
    eps = 1e-5
    fx = float(fn(x))
    step = 0.2
    for _ in range(max(1, int(max_iters))):
        grad = np.zeros_like(x)
        for i in range(x.size):
            xp = x.copy()
            xp[i] += eps
            xm = x.copy()
            xm[i] -= eps
            grad[i] = (float(fn(xp)) - float(fn(xm))) / (2.0 * eps)
        gnorm = float(np.linalg.norm(grad))
        if gnorm < 1e-7 or not np.isfinite(gnorm):
            break
        d = grad / max(gnorm, 1.0)
        improved = False
        s = step
        for _ in range(10):
            cand = x - s * d
            fc = float(fn(cand))
            if np.isfinite(fc) and fc < fx:
                x, fx = cand, fc
                step = min(1.0, s * 1.2)
                improved = True
                break
            s *= 0.5
        if not improved:
            break
    return x


class TPRegression:
    """Student-t Process regression (Shah et al. 2014; GPy ``TPRegression``; CIP-0052).

    Closed-form Student-t Process marginal likelihood and predictive distribution
    with degrees of freedom ``deg_free`` (``nu_eff = deg_free + 2``).
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        kernel: Any = None,
        deg_free: float = 5.0,
        jitter: float = 1e-8,
        name: str = "TP_regression",
    ) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        if self.X.ndim == 1:
            self.X = self.X[:, None]
        self.Y = np.asarray(Y, dtype=np.float64)
        if self.Y.ndim == 1:
            self.Y = self.Y[:, None]
        if float(deg_free) <= 0.0:
            raise ValueError("TPRegression requires deg_free > 0.0 (effective nu = deg_free + 2)")
        self.deg_free = float(deg_free)
        self.jitter = float(jitter)
        self.name = name
        self.kern = kernel if kernel is not None else kern_mod.RBF(self.X.shape[1])

    @property
    def _nu_eff(self) -> float:
        return self.deg_free + 2.0

    def _compute_posterior(self) -> Tuple[np.ndarray, np.ndarray, float, float]:
        K = np.asarray(self.kern.K(self.X), dtype=np.float64)
        Ky = K + self.jitter * np.eye(K.shape[0])
        L = np.linalg.cholesky(Ky)
        tmp = np.linalg.solve(L, self.Y)
        alpha = np.linalg.solve(L.T, tmp)
        beta = float(np.sum(alpha * self.Y))
        logdet = float(2.0 * np.sum(np.log(np.diag(L))))
        return L, alpha, beta, logdet

    def log_likelihood(self) -> float:
        import math

        L, alpha, beta, logdet = self._compute_posterior()
        nu = self._nu_eff
        n = self.Y.shape[0]
        ll = 0.5 * (
            -n * np.log((nu - 2.0) * np.pi)
            - logdet
            - (nu + n) * np.log(1.0 + beta / (nu - 2.0))
        )
        ll += math.lgamma(0.5 * (nu + n)) - math.lgamma(0.5 * nu)
        return float(ll)

    def predict(
        self, Xnew: np.ndarray, full_cov: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        Xnew = np.asarray(Xnew, dtype=np.float64)
        if Xnew.ndim == 1:
            Xnew = Xnew[:, None]
        L, alpha, beta, _ = self._compute_posterior()
        nu = self._nu_eff
        n = self.Y.shape[0]
        K_star = np.asarray(self.kern.K(self.X, Xnew), dtype=np.float64)
        mean = K_star.T @ alpha
        v = np.linalg.solve(L, K_star)
        scale = (nu + beta - 2.0) / (nu + n - 2.0)
        if full_cov:
            K_ss = np.asarray(self.kern.K(Xnew), dtype=np.float64)
            cov = scale * (K_ss - v.T @ v)
            return mean, cov
        K_ss_diag = np.diag(np.asarray(self.kern.K(Xnew), dtype=np.float64))
        var = scale * np.maximum(K_ss_diag - np.sum(v * v, axis=0), 0.0)
        return mean, var[:, None]

    def optimize(self, max_iters: int = 100) -> None:
        def obj(u: np.ndarray) -> float:
            self.deg_free = float(np.exp(np.clip(u[0], -10.0, 10.0)))
            return -self.log_likelihood()

        u0 = np.array([np.log(max(self.deg_free, 1e-6))])
        u_opt = _minimize_unconstrained(obj, u0, max_iters=max_iters)
        self.deg_free = float(np.exp(np.clip(u_opt[0], -10.0, 10.0)))


class WarpedGP:
    """Output-warped Gaussian Process (Snelson et al. 2004; GPy ``WarpedGP``; CIP-0052).

    Transforms targets ``z = warping_function.f(Y)``, fits a GP in warped space,
    and includes the Jacobian term ``sum(log(f'(Y)))`` in ``log_likelihood()``.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        kernel: Any = None,
        warping_function: Any = None,
        warping_terms: int = 3,
        name: str = "warped_gp",
    ) -> None:
        from .util.warping_functions import TanhFunction

        self.X = np.asarray(X, dtype=np.float64)
        if self.X.ndim == 1:
            self.X = self.X[:, None]
        self.Y_untransformed = np.asarray(Y, dtype=np.float64)
        if self.Y_untransformed.ndim == 1:
            self.Y_untransformed = self.Y_untransformed[:, None]
        self.kernel_spec = kernel if kernel is not None else kern_mod.RBF(self.X.shape[1])
        self.warping_function = (
            warping_function if warping_function is not None else TanhFunction(n_terms=warping_terms)
        )
        self.name = name
        self._gp = self._build_gp()

    def _build_gp(self) -> GPRegression:
        z = self.warping_function.f(self.Y_untransformed)
        return GPRegression(self.X, z, kernel=self.kernel_spec)

    def log_likelihood(self) -> float:
        gp = self._build_gp()
        return float(-gp.objective() + self.warping_function.log_jacobian(self.Y_untransformed))

    def optimize(self, max_iters: int = 50) -> None:
        w0 = self.warping_function.get_params()
        if w0.size > 0:
            def obj(w: np.ndarray) -> float:
                self.warping_function.set_params(w)
                return -self.log_likelihood()

            w_opt = _minimize_unconstrained(obj, w0, max_iters=max(1, max_iters // 2))
            self.warping_function.set_params(w_opt)
        self._gp = self._build_gp()
        self._gp.optimize(iters=max_iters)

    def predict(
        self, Xnew: np.ndarray, median: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        mu_z, var_z = self._gp.predict(Xnew)
        if median:
            mu_y = self.warping_function.f_inv(mu_z)
            # Delta-method variance approximation in y-space
            dy = np.maximum(self.warping_function.fgrad_y(mu_y), 1e-12)
            var_y = var_z / (dy * dy)
            return mu_y, var_y
        # Gauss-Hermite expectation
        pts, wts = np.polynomial.hermite.hermgauss(15)
        wts = wts / np.sqrt(np.pi)
        std_z = np.sqrt(np.maximum(var_z, 0.0))
        samples = np.stack(
            [self.warping_function.f_inv(mu_z + np.sqrt(2.0) * std_z * p) for p in pts],
            axis=0,
        )
        mu_y = np.tensordot(wts, samples, axes=(0, 0))
        var_y = np.tensordot(wts, (samples - mu_y) ** 2, axes=(0, 0))
        return mu_y, var_y


class InputWarpedGP:
    """Input-warped Gaussian Process (Snoek et al. 2014; GPy ``InputWarpedGP``; CIP-0052).

    Applies a Kumaraswamy (or custom) input warping ``X_w = warping_function.f(X)``
    before evaluating the GP.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        kernel: Any = None,
        warping_function: Any = None,
        warping_indices: Optional[Sequence[int]] = None,
        name: str = "input_warped_gp",
    ) -> None:
        from .util.input_warping_functions import KumarWarping

        self.X = np.asarray(X, dtype=np.float64)
        if self.X.ndim == 1:
            self.X = self.X[:, None]
        self.Y = np.asarray(Y, dtype=np.float64)
        if self.Y.ndim == 1:
            self.Y = self.Y[:, None]
        self.kernel_spec = kernel if kernel is not None else kern_mod.RBF(self.X.shape[1])
        self.warping_function = (
            warping_function
            if warping_function is not None
            else KumarWarping(self.X, warping_indices=warping_indices)
        )
        self.name = name
        self._gp = self._build_gp()

    def _build_gp(self) -> GPRegression:
        Xw = self.warping_function.f(self.X, test_data=False)
        return GPRegression(Xw, self.Y, kernel=self.kernel_spec)

    def log_likelihood(self) -> float:
        gp = self._build_gp()
        return float(-gp.objective())

    def optimize(self, max_iters: int = 50) -> None:
        w0 = self.warping_function.get_params()
        if w0.size > 0:
            def obj(w: np.ndarray) -> float:
                self.warping_function.set_params(w)
                return -self.log_likelihood()

            w_opt = _minimize_unconstrained(obj, w0, max_iters=max(1, max_iters // 2))
            self.warping_function.set_params(w_opt)
        self._gp = self._build_gp()
        self._gp.optimize(iters=max_iters)

    def predict(self, Xnew: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xw_new = self.warping_function.f(Xnew, test_data=True)
        return self._gp.predict(Xw_new)


class StateSpace(_CheckGradMixin, _StateSpace):
    """Continuous-discrete state-space GP (Kalman / RTS; CIP-004B).

    GPy-aligned entry point for 1-D temporal data. ``kernel`` must be an
    ``sde_*`` descriptor (or a sum/product of them). ``X`` is strictly
    increasing times (``N x 1``); ``Y`` is ``N x 1``.

    ``str`` / ``repr`` use the paramz-inspired table; ``optimize(messages=True)``
    streams ``OptimiserEvent`` progress like ``GPRegression``.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        kernel: Any,
        noise_variance: float = 1.0,
        verbosity: int = 0,
    ) -> None:
        spec = kern_mod.normalize_kernel_arg(kernel)
        if isinstance(spec, str):
            raise TypeError(
                "StateSpace requires a gpc.kern.sde_* kernel object "
                f"(got string {spec!r})"
            )
        super().__init__(
            X,
            Y,
            kernel=spec,
            noise_variance=float(noise_variance),
            verbosity=int(verbosity),
        )

    def __str__(self) -> str:  # noqa: D105
        return format_model_description(
            self.describe(),
            name="State space",
            objective=self.objective(),
        )

    def __repr__(self) -> str:  # noqa: D105
        return self.__str__()

    def _repr_html_(self) -> str:
        from ._display import format_model_description_html

        return format_model_description_html(
            self.describe(),
            name="State space",
            objective=self.objective(),
        )

    def optimize(
        self,
        iters: int = 100,
        messages: bool = False,
        callback: Callable[[OptimiserEvent], Any] | None = None,
    ) -> None:
        """Run SCG on kernel + observation-noise parameters.

        ``messages=True`` shows the paramz-style live table via ``OptimiserEvent``
        (same path as ``GPRegression``).
        """
        _StateSpace.optimize(
            self,
            iters=iters,
            messages=False,
            callback=_build_callback(
                self,
                messages=messages,
                callback=callback,
                display_name="State space",
                max_iters=iters,
            ),
        )


class IVM:
    """CIP-005E: Informative Vector Machine active-set GP classifier.

    Wraps CIvm: greedy active-set construction via differential entropy
    reduction (or random selection) with ADF EP likelihood updates.

    Parameters
    ----------
    X : array-like, shape (N, Q)
    Y : array-like, shape (N, 1) — binary labels (0/1 or ±1)
    kernel : str, default 'rbf'
        Kernel for the GP prior: 'rbf', 'mlp', or 'linear'.
    num_active : int, default 10
        Active set size M (at most N).
    select_crit : str, default 'entropy'
        Selection criterion: 'entropy', 'random' or 'expected'. 'entropy'
        prefers points the model gets badly wrong, so a few wrong labels can
        ruin the fit. It also often fails when ``optimize`` learns the kernel
        parameters, even with clean labels. 'expected' averages over the label
        the model predicts, and is the most accurate given enough points.
        'random' is more reliable with few. See
        docs/tutorials/ivm_selection.md (CIP-0072).
    verbosity : int, default 0
        Verbosity level passed to CIvm (0 = silent).
    """

    def __init__(
        self,
        X,
        Y,
        kernel: str = "rbf",
        num_active: int = 10,
        select_crit: str = "entropy",
        verbosity: int = 0,
    ):
        import numpy as np
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64).reshape(-1, 1)
        self._model = _IVM(X, Y, kernel, int(num_active), select_crit, verbosity)

    def select_points(self):
        """Run greedy active-set selection (num_active iterations)."""
        self._model.select_points()
        return self

    def optimize(self, kern_iters: int = 100, noise_iters: int = 100):
        """Select active set and optimise kernel + noise hyperparameters."""
        self._model.optimize(kern_iters, noise_iters)
        return self

    def predict_proba(self, Xtest):
        """Return P(y=1 | X*) via probit squash of posterior latent.

        Parameters
        ----------
        Xtest : array-like, shape (Ntest, Q)

        Returns
        -------
        prob : ndarray, shape (Ntest, 1)
        """
        import numpy as np
        return self._model.predict_proba(np.asarray(Xtest, dtype=np.float64))

    def predict_noiseless(self, Xtest):
        """Return (mean, var) of the latent posterior at test points.

        Returns
        -------
        (mean, var) : tuple of ndarray, each shape (Ntest, 1)
        """
        import numpy as np
        return self._model.predict_noiseless(np.asarray(Xtest, dtype=np.float64))

    @property
    def n(self):
        """Number of training points."""
        return self._model.n

    @property
    def input_dim(self):
        """Input dimensionality."""
        return self._model.input_dim

    @property
    def num_active(self):
        """Active set size (M)."""
        return self._model.num_active

    @property
    def kernel_type(self):
        """Kernel name string."""
        return self._model.kernel_type


class SVM:
    """Support vector machine for two classes (CIP-0071).

    A non-probabilistic baseline for :class:`IVM` and :class:`GPClassification` that
    accepts the same kernels. It has no marginal likelihood: the kernel parameters and
    ``C`` are not learnt, so choose them by cross-validation. ``decision_function``
    returns distances in feature space, not probabilities.

    Parameters
    ----------
    X : array-like, shape (N, Q)
    y : array-like, shape (N,) or (N, 1)
        Numeric labels with exactly two distinct values.
    kernel : gpc.kern kernel, optional
        Default ``RBF(Q)``. An RBF lengthscale of ``l`` is scikit-learn's
        ``gamma = 1 / (2 * l**2)``.
    C : float, default 1.0
        Penalty for points inside the margin. Multiplying the kernel's variance by a
        constant has the same effect on the labels as multiplying ``C`` by it.
    """

    def __init__(self, X, y, kernel=None, C: float = 1.0):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X must have shape (N, Q)")
        if y.dtype.kind not in "biuf":
            raise TypeError("labels must be numeric")
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.shape != (X.shape[0],):
            raise ValueError("y must have one label for each row of X")
        if kernel is None:
            kernel = kern_mod.RBF(X.shape[1])
        parts = kern_mod.normalize_kernel_arg(kernel)
        if isinstance(parts, str):
            raise TypeError("kernel must be a gpc.kern kernel, not a name")
        self._model = _SVM(X, y.astype(np.float64)[:, None], parts, float(C))
        #: The two labels, in ascending order; the second is the positive class.
        self.classes_ = np.unique(y)

    @classmethod
    def load(cls, path: str) -> "SVM":
        """Load a model written by :meth:`save`. It predicts but cannot be refitted."""
        self = cls.__new__(cls)
        self._model = _SVM.load(str(path))
        self.classes_ = np.array([self._model.negative_label, self._model.positive_label])
        return self

    def save(self, path: str) -> None:
        """Write the fitted model, with its support vectors only, to a ``.model`` file."""
        self._model.save(str(path))

    def fit(self, tol: float = 1e-3, cache_mb: float = 200.0, shrinking: bool = True) -> "SVM":
        """Solve the training problem.

        ``tol`` is the largest violation of the optimality conditions that is accepted.
        ``cache_mb`` limits the memory for kernel rows, and with ``shrinking`` affects
        the time taken but not the solution.
        """
        self._model.fit(float(tol), float(cache_mb), bool(shrinking))
        if not self._model.converged:
            warnings.warn("SVM stopped at its iteration limit before converging",
                          RuntimeWarning, stacklevel=2)
        return self

    def decision_function(self, Xtest):
        """Decision values, shape (Ntest,): positive for ``classes_[1]``."""
        return self._model.decision_function(np.asarray(Xtest, dtype=np.float64))[:, 0]

    def predict(self, Xtest):
        """Labels, shape (Ntest,), as supplied in ``y``."""
        return self.classes_[(self.decision_function(Xtest) > 0).astype(int)]

    def _fitted(self):
        if not self._model.fitted:
            raise GpcError("the SVM has not been fitted")
        return self._model

    @property
    def support_(self):
        """Row numbers of the support vectors in the training data, ascending."""
        return np.array(self._fitted().support, dtype=int)

    @property
    def support_vectors_(self):
        """Support vectors, shape (M, Q)."""
        return self._fitted().support_vectors

    @property
    def dual_coef_(self):
        """Signed dual variables ``y_i * alpha_i`` of the support vectors, shape (M,)."""
        return self._fitted().dual_coef[:, 0]

    @property
    def intercept_(self) -> float:
        """Constant term of the decision function."""
        return self._fitted().intercept

    @property
    def dual_objective_(self) -> float:
        """Value of the dual objective, which ``fit`` minimises."""
        return self._fitted().dual_objective

    @property
    def n_iter_(self) -> int:
        """Number of pairs of dual variables updated."""
        return int(self._fitted().iterations)

    @property
    def C(self) -> float:
        """Penalty for points inside the margin."""
        return self._model.C

    @property
    def n(self) -> int:
        """Number of training points."""
        return self._model.n

    @property
    def input_dim(self) -> int:
        """Input dimensionality."""
        return self._model.input_dim

    def __str__(self) -> str:
        return self._model.display()


class TranscriptionRegulation:
    """Nonlinear ODE latent-force model for transcriptional regulation (CIP-0063).

    Observation times ``t_obs`` must lie on even nodes of a uniform time grid
    of odd length ``grid_points`` spanning ``[min(t_obs), max(t_obs)]``. The
    reference gene's sensitivity is pinned by default (``pin_reference_gene``);
    vague gamma / Gaussian priors are placed on basal, decay and init, and on
    the sensitivity of every non-reference gene, so the kinetic target is proper.
    """

    def __init__(
        self,
        t_obs: np.ndarray,
        Y: np.ndarray,
        Y_var: np.ndarray | None = None,
        grid_points: int = 121,
        responses: str | Sequence[str] = "activation",
        link: str = "exp",
        pin_reference_gene: int = 0,
        kern_variance: float = 1.0,
        kern_inverse_width: float = 1.0,
        add_default_priors: bool = True,
    ) -> None:
        t = np.asarray(t_obs, dtype=float).reshape(-1)
        y = np.asarray(Y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        yv = None if Y_var is None else np.asarray(Y_var, dtype=float)
        self._model = _TranscriptionRegulation(
            t,
            y,
            Y_var=yv,
            grid_points=int(grid_points),
            responses=responses,
            link=link,
            pin_reference_gene=int(pin_reference_gene),
            kern_variance=float(kern_variance),
            kern_inverse_width=float(kern_inverse_width),
        )
        if add_default_priors:
            for j in range(self._model.num_genes):
                self._model.add_prior(j, "basal", "gamma:1,1")
                self._model.add_prior(j, "decay", "gamma:1,1")
                self._model.add_prior(j, "init", "gaussian:1")
                if j != pin_reference_gene:
                    self._model.add_prior(j, "sensitivity", "gamma:1,1")

    @property
    def num_genes(self) -> int:
        return int(self._model.num_genes)

    @property
    def num_obs(self) -> int:
        return int(self._model.num_obs)

    @property
    def grid_points(self) -> int:
        return int(self._model.grid_points)

    def grid(self) -> np.ndarray:
        return np.asarray(self._model.grid()).reshape(-1)

    def set_kinetics(self, gene: int, **kwargs: Any) -> None:
        self._model.set_kinetics(gene, **kwargs)

    def add_prior(self, gene: int, which: str, spec: str) -> None:
        self._model.add_prior(gene, which, spec)

    def fix_sensitivity(self, gene: int, fix: bool = True) -> None:
        self._model.fix_sensitivity(gene, fix)

    def fix_gamma(self, gene: int, fix: bool = True) -> None:
        self._model.fix_gamma(gene, fix)

    def fix_sigma(self, gene: int, fix: bool = True) -> None:
        self._model.fix_sigma(gene, fix)

    def log_lik(self, f: np.ndarray) -> float:
        return float(self._model.log_lik(np.asarray(f, dtype=float).reshape(-1)))

    def sample(self, **kwargs: Any) -> dict[str, Any]:
        return self._model.sample(**kwargs)

    def elliptical_slice(self, **kwargs: Any) -> dict[str, Any]:
        return self._model.elliptical_slice(**kwargs)

    def control_variables(self, **kwargs: Any) -> dict[str, Any]:
        return self._model.control_variables(**kwargs)


__all__ = [
    "GPRegression",
    "SparseGPRegression",
    "GPClassification",
    "GPCoregionalizedRegression",
    "GPLVM",
    "BayesianGPLVM",
    "BayesianGPLVMMiniBatch",
    "MRD",
    "DeepGPLVM",
    "DeepGP",
    "CSvgp",
    "SVGP",
    "SviBayesianGPLVM",
    "SparseGPClassification",
    "SparseGPClassificationUncertainInput",
    "GPHeteroscedasticRegression",
    "TPRegression",
    "WarpedGP",
    "InputWarpedGP",
    "StateSpace",
    "IVM",
    "SVM",
    "TranscriptionRegulation",
]
