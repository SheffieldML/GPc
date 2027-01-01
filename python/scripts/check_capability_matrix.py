#!/usr/bin/env python3
"""CIP-0060 / CIP-0066: fail if public gpc modelling names lack a capability-matrix row.

Checks two pins:

* GPy 1.16.0 (docs/gpy-116-capability-matrix.md): every public model name mapped.
* GPy 1.20.0 (docs/gpy-120-capability-matrix.md): a delta over 1.16. Model names
  are checked against the 1.20 rows plus the inherited 1.16 matrix; every 1.20
  surface listed in CIP-0066 must have a row; Status cells must use the legend.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
MATRIX_116 = REPO / "docs" / "gpy-116-capability-matrix.md"
MATRIX_120 = REPO / "docs" / "gpy-120-capability-matrix.md"

STATUS_LEGEND = {"ok", "thin", "missing", "nongoal", "deferred (1.20.x)"}

# CIP-0066 surfaces that GPy 1.20 adds or changes; each needs a 1.20 row.
EXPECTED_120_SURFACES = [
    "sparse_linalg",
    "AperiodicMatern32",
    "AperiodicMatern52",
    "LFM1",
    "paramz",
    "require_priors",
    "ParameterTree",
    "CIP-0018",
    "CIP-0019",
    "CIP-001A",
]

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
    "SVM",
]


def _read(path: pathlib.Path) -> str:
    if not path.is_file():
        raise SystemExit(f"missing capability matrix: {path}")
    return path.read_text(encoding="utf-8")


def _mentioned(name: str, text: str) -> bool:
    # Match as a table cell / backtick / plain token.
    return bool(
        re.search(rf"`[^`]*\b{re.escape(name)}\b[^`]*`", text)
        or re.search(rf"\b{re.escape(name)}\b", text)
    )


def _table_rows(text: str) -> list[list[str]]:
    """Data rows of 7-column matrix tables (header and separator rows dropped)."""
    rows = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 7 or set("".join(cells)) <= set("-: "):
            continue
        if cells[5] == "Status":
            continue
        rows.append(cells)
    return rows


def _check_models(label: str, text: str) -> int:
    missing_names = [n for n in EXPECTED_MODELS
                     if n not in INFRA_ALLOW and not _mentioned(n, text)]
    if missing_names:
        print(f"[{label}] unmapped public model names (add a matrix row or nongoal):",
              file=sys.stderr)
        for n in missing_names:
            print(f"  - {n}", file=sys.stderr)
        return 1
    print(f"[{label}] {len(EXPECTED_MODELS)} model names mapped")
    return 0


def _check_missing(label: str, text: str, strict: bool) -> int:
    n = sum(1 for r in _table_rows(text) if r[5].lower() == "missing")
    if strict and n:
        print(f"[{label}] matrix still has {n} Status=missing row(s)", file=sys.stderr)
        return 1
    if n:
        print(f"[{label}] note: {n} Status=missing row(s) (ok until --strict-missing)")
    return 0


def _check_120(text_120: str) -> int:
    rc = 0
    rows = _table_rows(text_120)
    bad = [r[0] for r in rows if r[5] not in STATUS_LEGEND]
    if bad:
        print("[1.20] rows with a Status outside the legend:", file=sys.stderr)
        for b in bad:
            print(f"  - {b}", file=sys.stderr)
        rc = 1
    joined = "\n".join(" | ".join(r) for r in rows)
    absent = [s for s in EXPECTED_120_SURFACES if s not in joined]
    if absent:
        print("[1.20] CIP-0066 surfaces without a row:", file=sys.stderr)
        for s in absent:
            print(f"  - {s}", file=sys.stderr)
        rc = 1
    if "gpy-116-capability-matrix.md" not in text_120:
        print("[1.20] matrix must link the inherited 1.16 matrix", file=sys.stderr)
        rc = 1
    if rc == 0:
        print(f"[1.20] {len(rows)} delta rows; {len(EXPECTED_120_SURFACES)} CIP-0066 surfaces covered")
    return rc


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strict-missing", action="store_true",
                   help="Also fail if a checked matrix still contains Status=missing rows")
    p.add_argument("--pin", choices=("1.16", "1.20", "all"), default="all",
                   help="Which GPy pin to check (default: both)")
    args = p.parse_args(argv)

    rc = 0
    text_116 = _read(MATRIX_116)
    if args.pin in ("1.16", "all"):
        rc |= _check_models("1.16", text_116)
        rc |= _check_missing("1.16", text_116, args.strict_missing)
    if args.pin in ("1.20", "all"):
        text_120 = _read(MATRIX_120)
        rc |= _check_models("1.20", text_120 + "\n" + text_116)
        rc |= _check_120(text_120)
        rc |= _check_missing("1.20", text_120, args.strict_missing)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
