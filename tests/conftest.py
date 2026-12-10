"""Shared test fixtures.

The simulated night scenario that used to be generated here was removed in
BUILD_SPEC_V2 Phase 0 (real AU-AIR data only). The AU-AIR fixtures
(`tests/fixtures/auair_mini/`) are added in Phase 1 and used from Phase 6.
"""
from __future__ import annotations

import pytest

from src.config import get_settings


@pytest.fixture(scope="session")
def settings():
    return get_settings()
