#!/usr/bin/env python3
"""CIP-0060: fail if public gpc modelling names lack a capability-matrix row.

Parses docs/gpy-116-capability-matrix.md for Status cells and known gpc entry
points, then compares against gpc.models public classes / gpc.__all__ model names.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
MATRIX = REPO / "docs" / "gpy-116-capability-matrix.md"

# Top-level / models names that must appear in the matrix (or be listed here as
# intentional infrastructure, not modelling surfaces).
INFRA_ALLOW = {
    "Matrix",
    "GpcError",
    "OptimiserEvent",
    "OptimiserPhase",
    "ModelDescription",
    "ParamRow",
    "OptimiserTableProgress",
    "Leaf",
    "Node",
    "ParameterTree",
}

# GPy-facing model classes expected from gpc.models (static; avoids importing _gpc).
EXPECTED_MODELS = [
    "GPRegression",
    "SparseGPRegression",
    "GPClassification",
    "SparseGPClassification",
    "SparseGPClassificationUncertainInput",
    "GPCoregionalizedRegression",
    "GPHeteroscedasticRegression",
    "GPLVM",
    "BayesianGPLVM",
    "BayesianGPLVMMiniBatch",
    "SviBayesianGPLVM",
    "MRD",
    "DeepGP",
    "CSvgp",
    "SVGP",
    "TPRegression",
    "WarpedGP",
    "InputWarpedGP",
    "StateSpace",
    "IVM",
]


def _matrix_text() -> str:
    if not MATRIX.is_file():
        raise SystemExit(f"missing capability matrix: {MATRIX}")
    return MATRIX.read_text(encoding="utf-8")


def _mentioned(name: str, text: str) -> bool:
    # Match as a table cell / backtick / plain token.
    return bool(
        re.search(rf"`[^`]*\b{re.escape(name)}\b[^`]*`", text)
        or re.search(rf"\b{re.escape(name)}\b", text)
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strict-missing", action="store_true",
                   help="Also fail if the matrix still contains Status=missing rows")
    args = p.parse_args(argv)

    text = _matrix_text()
    missing_names: list[str] = []
    for name in EXPECTED_MODELS:
        if name in INFRA_ALLOW:
            continue
        if not _mentioned(name, text):
            missing_names.append(name)

    missing_rows = re.findall(
        r"^\|([^|\n]+)\|([^|\n]+\|){4,}\s*missing\s*\|",
        text,
        flags=re.I | re.M,
    )

    rc = 0
    if missing_names:
        print("Unmapped public model names (add a matrix row or nongoal):",
              file=sys.stderr)
        for n in missing_names:
            print(f"  - {n}", file=sys.stderr)
        rc = 1
    else:
        print(f"check_capability_matrix: {len(EXPECTED_MODELS)} model names mapped")

    if args.strict_missing and missing_rows:
        print(f"Matrix still has {len(missing_rows)} Status=missing row(s)",
              file=sys.stderr)
        rc = 1
    elif missing_rows:
        print(f"note: {len(missing_rows)} Status=missing row(s) (ok until --strict-missing)")

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
