"""Select the checked harmonic source before importing any solver tests."""

from pathlib import Path

import pytest

from mode_analysis.reference import verify_reference


def pytest_addoption(parser):
    parser.addoption(
        "--harmonic-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="NEGFPy Harmonic checkout (defaults to parent of mode-analysis)",
    )


def pytest_configure(config):
    try:
        verify_reference(config.getoption("--harmonic-root"))
    except (ValueError, OSError) as exc:
        raise pytest.UsageError(f"Supply a verified --harmonic-root. {exc}") from exc
