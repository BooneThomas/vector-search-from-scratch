"""Shared fixtures and markers for the test suite."""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line("markers", "data: tests that require real datasets")
    config.addinivalue_line("markers", "slow: tests that take more than 30 seconds")
