"""Light Python façade over GPc (CIP-001D / REQ-000E).

This package is an ease-of-use boundary for GPy users. Modelling stays in the
C++ core; NumPy arrays cross the process boundary only.

GPy-shaped entry points::

    import gpc
    k = gpc.kern.RBF(1)  # CIP-0027: Bias/White opt-in; noise is likelihood.variance
    m = gpc.models.GPRegression(X, Y, kernel=k)

String-kernel constructors remain available for the CIP-0027 signal-only
default (``gpc.GPRegression(X, Y)`` / ``kernel='rbf'``; noise is
``likelihood.variance``).
"""

from __future__ import annotations

from . import core, emukit, inference, kern, likelihoods, mappings, models, priors, util
from .core import Leaf, Node, ParameterTree
from ._display import OptimiserTableProgress, format_model_description
from ._gpc import (
    GpcError,
    Matrix,
    ModelDescription,
    OptimiserEvent,
    OptimiserPhase,
    ParamRow,
    matrix_from_numpy,
    get_num_threads,
    matrix_to_numpy,
    set_num_threads,
)
from .models import (
    BayesianGPLVM,
    BayesianGPLVMMiniBatch,
    CSvgp,
    DeepGP,
    DeepGPLVM,
    GPClassification,
    GPCoregionalizedRegression,
    GPHeteroscedasticRegression,
    GPLVM,
    GPRegression,
    InputWarpedGP,
    IVM,
    MRD,
    SVGP,
    SVM,
    SparseGPClassification,
    SparseGPClassificationUncertainInput,
    SparseGPRegression,
    StateSpace,
    SviBayesianGPLVM,
    TPRegression,
    TranscriptionRegulation,
    WarpedGP,
)

__all__ = [
    "get_num_threads",
    "set_num_threads",
    "GPRegression",
    "SparseGPRegression",
    "GPClassification",
    "GPCoregionalizedRegression",
    "GPHeteroscedasticRegression",
    "GPLVM",
    "BayesianGPLVM",
    "BayesianGPLVMMiniBatch",
    "MRD",
    "DeepGP",
    "DeepGPLVM",
    "CSvgp",
    "SVGP",
    "SviBayesianGPLVM",
    "SparseGPClassification",
    "SparseGPClassificationUncertainInput",
    "TPRegression",
    "WarpedGP",
    "InputWarpedGP",
    "IVM",
    "SVM",
    "StateSpace",
    "TranscriptionRegulation",
    "likelihoods",
    "Matrix",
    "GpcError",
    "OptimiserEvent",
    "OptimiserPhase",
    "ModelDescription",
    "ParamRow",
    "format_model_description",
    "OptimiserTableProgress",
    "matrix_from_numpy",
    "matrix_to_numpy",
    "inference",
    "kern",
    "core",
    "Leaf",
    "Node",
    "ParameterTree",
    "mappings",
    "models",
    "priors",
    "util",
    "emukit",
    "__version__",
]

__version__ = "0.1.2"
