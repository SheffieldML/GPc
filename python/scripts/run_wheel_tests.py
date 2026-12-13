#!/usr/bin/env python3
"""CIP-0060: wheel pytest after cibuildwheel installs the repaired wheel.

Do **not** copy ``tests/`` out of ``{package}``: several modules resolve the
repo root via ``Path(__file__).parents[2]`` and break under a temp tree.

``release_validation`` used to be a Python package (``__init__.py``), which made
pytest put ``{package}`` on ``sys.path`` and shadow the installed wheel with
source-tree ``gpc`` (no ``_gpc``). Package markers are gone and persistence
imports are lazy, so both suites run in place with ``pythonpath`` cleared.

Unit tests and ``-m release`` stay as separate invocations so the marker never
collects all of ``tests/`` first.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} PACKAGE_DIR", file=sys.stderr)
        return 2
    pkg = pathlib.Path(argv[1]).resolve()
    tests = pkg / "tests"
    release = pkg / "release_validation"
    if not tests.is_dir() or not release.is_dir():
        print(f"missing tests/ or release_validation/ under {pkg}", file=sys.stderr)
        return 2

    # Prove the installed wheel wins before spending time on the suite.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import gpc, gpc._gpc; print(gpc.__file__); print(gpc._gpc.__file__)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        sys.stderr.write(probe.stdout)
        sys.stderr.write(probe.stderr)
        print("run_wheel_tests: installed gpc._gpc import failed", file=sys.stderr)
        return probe.returncode
    print("run_wheel_tests: using", probe.stdout.strip().replace("\n", " | "))

    common = ["-q", "-o", "pythonpath="]
    subprocess.check_call(
        [sys.executable, "-m", "pytest", str(tests), *common]
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pytest",
            str(release),
            "-m",
            "release",
            *common,
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
