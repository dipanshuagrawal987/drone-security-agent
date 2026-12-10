"""Shared test fixtures.

The demo scenario is generated ONCE per test session into a temporary folder
(fixed seed, so it is identical to the real demo), and the full pipeline is
run once on it. Most tests then just query the resulting database.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import get_settings


@pytest.fixture(scope="session")
def settings():
    return get_settings()


@pytest.fixture(scope="session")
def scenario_dir(tmp_path_factory) -> Path:
    from src.sim.render import ensure_scenario
    folder = tmp_path_factory.mktemp("scenario") / "night_demo"
    return ensure_scenario("night_demo", out_dir=folder, force=True)


@pytest.fixture(scope="session")
def ground_truth(scenario_dir) -> dict:
    return json.loads((scenario_dir / "ground_truth.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def actors(ground_truth) -> dict:
    return {a["actor_id"]: a for a in ground_truth["actors"]}


@pytest.fixture(scope="session")
def pipeline_run(scenario_dir, tmp_path_factory):
    """Run edge -> uploader -> cloud once. Returns (db, report, seconds)."""
    import time

    from src.cloud.pipeline import run_scenario_pipeline
    out = tmp_path_factory.mktemp("cloud")
    t0 = time.time()
    db, report = run_scenario_pipeline(scenario_dir, db_path=out / "cloud.db",
                                       track_path=out / "drone_track.json",
                                       alarm_path=out / "edge_alarms.jsonl")
    return db, report, time.time() - t0


@pytest.fixture(scope="session")
def db(pipeline_run):
    return pipeline_run[0]
