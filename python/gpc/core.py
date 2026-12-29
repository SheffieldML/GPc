"""GPy-shaped ParameterTree façade (CIP-005F Phase C).

This is a snapshot of the C++ parameters, not a ``paramz`` clone. Values are
copied at construction, in the units each leaf's name states. JAX pytree
registration is optional and is skipped if JAX is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping
from typing import Any, Optional, Union

import numpy as np


def _readonly(array: Any) -> np.ndarray:
    array = np.asarray(array)
    array = np.array(array, copy=True)
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class Leaf:
    """One parameter array, stored flat in C order (GPy ``ParameterTree.Leaf``)."""

    name: str
    shape: tuple[int, ...]
    values: np.ndarray
    transforms: tuple[tuple[object, np.ndarray], ...]
    fixed: np.ndarray
    priors: tuple[tuple[object, np.ndarray], ...] = ()

    @property
    def size(self) -> int:
        return int(self.values.size)


@dataclass(frozen=True)
class Node:
    """Named nesting; children are ``Node`` or ``Leaf`` in C++ insertion order."""

    name: str
    children: tuple[Union["Node", Leaf], ...]


def _leaf_from_dict(d: Mapping[str, Any]) -> Leaf:
    transforms = []
    for item in d.get("transforms", ()):
        ttype, indices = item[0], item[1]
        transforms.append((str(ttype), _readonly(np.asarray(indices, dtype=int))))
    priors = []
    for item in d.get("priors", ()):
        ptype, indices = item[0], item[1]
        priors.append((str(ptype), _readonly(np.asarray(indices, dtype=int))))
    shape = tuple(int(s) for s in d.get("shape", (1,)))
    return Leaf(
        name=str(d["name"]),
        shape=shape if shape else (1,),
        values=_readonly(d["values"]),
        transforms=tuple(transforms),
        fixed=_readonly(np.asarray(d.get("fixed", False), dtype=bool)),
        priors=tuple(priors),
    )


def _node_from_dict(d: Mapping[str, Any]) -> Union[Node, Leaf]:
    if d.get("kind") == "leaf":
        return _leaf_from_dict(d)
    children = tuple(_node_from_dict(c) for c in d.get("children", ()))
    return Node(name=str(d.get("name", "")), children=children)


def _iter_leaves(node: Union[Node, Leaf]):
    if isinstance(node, Leaf):
        yield node
        return
    for child in node.children:
        yield from _iter_leaves(child)


def _dummy_X(kern: Any, X: Any | None) -> np.ndarray:
    if X is not None:
        Xa = np.asarray(X, dtype=float)
        return Xa[:, None] if Xa.ndim == 1 else Xa
    dim = getattr(kern, "input_dim", None)
    if dim is None:
        leaves = getattr(kern, "_leaves", None) or getattr(kern, "_factors", None)
        if leaves:
            dim = getattr(leaves[0], "input_dim", 1)
    return np.zeros((2, int(dim or 1)))


class ParameterTree:
    """Immutable view of kernel or model parameters (GPy 1.20 ``ParameterTree``).

    Build with :meth:`from_kern` or :meth:`from_model`. Leaves hold every stored
    value in natural units: ``rbf.lengthscale`` is the lengthscale, although GPc
    stores its inverse square. :meth:`flatten` is the optimiser vector, which is
    in stored coordinates and leaves out fixed and tied entries.
    """

    __slots__ = (
        "_root",
        "_leaves",
        "_aliases",
        "_flatten",
        "_parts",
        "_X",
        "_opt_flatten",
    )

    def __init__(
        self,
        root: Node,
        aliases: Optional[Mapping[str, str]] = None,
        flatten: Any | None = None,
    ) -> None:
        self._root = root
        self._leaves = tuple(_iter_leaves(root))
        self._aliases = MappingProxyType(dict(aliases or {}))
        if flatten is None:
            self._flatten = _readonly(np.zeros(0))
        else:
            self._flatten = _readonly(np.asarray(flatten, dtype=float).ravel())
        self._parts: list | None = None
        self._X: np.ndarray | None = None
        self._opt_flatten: np.ndarray | None = None

    @classmethod
    def _from_snap(cls, snap: Mapping[str, Any]) -> "ParameterTree":
        root_obj = _node_from_dict(snap["root"])
        if isinstance(root_obj, Leaf):
            root = Node(name=root_obj.name, children=(root_obj,))
        else:
            root = root_obj
        tree = cls(root, aliases=snap.get("aliases") or {}, flatten=snap.get("flatten"))
        if "opt_params" in snap:
            tree._opt_flatten = _readonly(np.asarray(snap["opt_params"], dtype=float).ravel())
        return tree

    @classmethod
    def from_kern(cls, kern: Any, X: Any | None = None) -> "ParameterTree":
        """Snapshot a ``gpc.kern.Kern`` descriptor via a temporary ``CKern``."""
        from ._gpc import kern_param_tree

        Xa = np.ascontiguousarray(_dummy_X(kern, X), dtype=float)
        snap = kern_param_tree(kern.to_parts(), Xa)
        tree = cls._from_snap(snap)
        tree._parts = list(kern.to_parts())
        tree._X = Xa
        return tree

    @classmethod
    def from_model(cls, model: Any) -> "ParameterTree":
        """Snapshot a model with ``param_tree()``: dense, sparse or SVGP regression."""
        if not hasattr(model, "param_tree"):
            raise TypeError(
                "ParameterTree.from_model expects a model with param_tree(): "
                "GPRegression, SparseGPRegression, CSvgp or SVGP."
            )
        return cls._from_snap(model.param_tree())

    @property
    def root(self) -> Node:
        return self._root

    @property
    def leaves(self) -> tuple[Leaf, ...]:
        return self._leaves

    @property
    def aliases(self) -> Mapping[str, str]:
        return self._aliases

    @property
    def size(self) -> int:
        return sum(leaf.size for leaf in self._leaves)

    def flatten(self) -> np.ndarray:
        """Unconstrained free coordinates (ties and fixed entries omitted)."""
        if self._opt_flatten is not None:
            return np.array(self._opt_flatten, copy=True)
        return np.array(self._flatten, copy=True)

    def unflatten(self, vector: Any) -> dict[str, np.ndarray]:
        """Map an optimiser vector to constrained leaf values (does not mutate)."""
        from ._gpc import kern_unflatten_param_tree

        vec = np.ascontiguousarray(np.asarray(vector, dtype=float).ravel())
        if self._parts is None:
            raise TypeError(
                "unflatten is implemented for from_kern snapshots; "
                "from_model.flatten() matches getOptParams / set_opt_params."
            )
        snap = kern_unflatten_param_tree(self._parts, self._X, vec)
        return {
            str(leaf["name"]): np.array(leaf["values"], copy=True)
            for leaf in snap["leaves"]
        }

    def get_by_path(self, path: str) -> np.ndarray:
        """Return a copy of the leaf whose name matches ``path``, in its own shape.

        The model paths ``kern.*`` and ``Gaussian_noise.variance`` also work.
        """
        name = path[5:] if path.startswith("kern.") else path
        if name in ("Gaussian_noise.variance", "noise.variance"):
            name = "likelihood.variance"
        for leaf in self._leaves:
            if leaf.name == name or leaf.name.endswith("." + name):
                return np.array(leaf.values, copy=True).reshape(leaf.shape)
        raise KeyError(path)

    def __getitem__(self, path: str) -> np.ndarray:
        return self.get_by_path(path)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        hits = [
            child
            for child in self._root.children
            if (isinstance(child, Node) and child.name == name)
            or (isinstance(child, Leaf) and (child.name == name or child.name.endswith("." + name)))
        ]
        if len(hits) == 1:
            return hits[0]
        raise AttributeError(name)


def _register_jax() -> None:
    try:
        from jax.tree_util import register_pytree_node
    except ImportError:
        return

    def _flatten(tree: ParameterTree):
        return (tree.flatten(),), (tree.root, dict(tree.aliases))

    def _unflatten(aux, children):
        root, aliases = aux
        return ParameterTree(root, aliases=aliases, flatten=children[0])

    register_pytree_node(ParameterTree, _flatten, _unflatten)


_register_jax()
