"""Shared test fixtures and a safety guard.

The tests use only the small real-data fixture in tests/fixtures/auair_mini/
(100 AU-AIR frames, 2 MB) and hand-built inputs. The guard below makes any
test FAIL if it tries to open the real 2.3 GB AU-AIR zips, so the suite can
never silently depend on the dataset (BUILD_SPEC_V2 Section 8).
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from src.config import get_settings

REAL_ZIPS = {"auair2019data.zip", "auair2019annotations.zip"}


class _GuardedZipFile(zipfile.ZipFile):
    def __init__(self, file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).name in REAL_ZIPS:
            raise RuntimeError(f"tests must not open the real AU-AIR dataset ({Path(file).name}); "
                               "use tests/fixtures/auair_mini")
        super().__init__(file, *args, **kwargs)


@pytest.fixture(scope="session", autouse=True)
def no_real_dataset():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(zipfile, "ZipFile", _GuardedZipFile)
        yield


@pytest.fixture(scope="session")
def settings():
    return get_settings()
