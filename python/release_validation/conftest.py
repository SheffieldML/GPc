"""Pytest config for release_validation idioms."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "release: CIP-0060 release-validation idiom / persistence gate",
    )
