#!/usr/bin/env python3
"""CIP-0060: run wheel pytest suites away from the source-tree package dir.

cibuildwheel's ``{package}`` directory still contains source ``gpc/`` without
``_gpc``. Collecting tests next to that tree (or treating ``release_validation``
as a package) puts the source tree on ``sys.path`` and shadows the installed
wheel. Copy both suites to a temp directory first, then invoke pytest twice so
``-m release`` never collects ``tests/``.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile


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

    td = pathlib.Path(tempfile.mkdtemp(prefix="gpc-wheel-tests-"))
    try:
        shutil.copytree(tests, td / "tests")
        shutil.copytree(release, td / "rv")
        # Never treat the copied trees as importable packages next to source gpc.
        for marker in (
            td / "tests" / "__init__.py",
            td / "rv" / "__init__.py",
            td / "rv" / "idioms" / "__init__.py",
        ):
            marker.unlink(missing_ok=True)

        # Match the prior green unit-test invocation; only clear pyproject pythonpath.
        common = ["-q", "-o", "pythonpath="]
        subprocess.check_call(
            [sys.executable, "-m", "pytest", str(td / "tests"), *common]
        )
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pytest",
                str(td / "rv"),
                "-m",
                "release",
                *common,
            ]
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
