"""Whole run on the 100-frame AU-AIR fixture: database, track, thumbnails, frame lookup.

Uses tests/fixtures/auair_mini (2 MB of real frames), never the 2.3 GB zip.
Everything is written to a temporary folder.
"""
import json
from pathlib import Path

import pytest

from src.cloud.coverage import CoverageIndex
from src.cloud.db import CloudDB
from src.cloud.derived import get_derived
from src.cloud.frame_index import FrameIndex, object_matches, where_text
from src.cloud.pipeline import run_session
from src.edge.auair_source import AuairDataset

FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"


@pytest.fixture(scope="module")
def run(settings, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    db, report = run_session(SESSION, "A", settings, ds, out_base=out)
    return db, report, out / SESSION / "A_annotated"


def test_run_writes_all_files(run):
    db, report, folder = run
    for name in ("cloud.db", "track.json", "report.json", "thumbs/index.json"):
        assert (folder / name).exists(), name
    assert report["frames_processed"] == 100
    assert report["objects"] >= 1 and report["sightings"] > 0
    assert report["thumbnails"] >= 4 and report["thumbs_mb"] < 1
    track = json.loads((folder / "track.json").read_text(encoding="utf-8"))
    assert len(track["rows"]) == 100


def test_database_matches_report(run):
    db, report, _ = run
    assert db.query("SELECT COUNT(*) FROM sightings")[0][0] == report["sightings"]
    assert len(db.alerts()) == report["alerts"]
    assert db.get_meta("stage") == "A" and db.get_meta("reference_point")["lat"] == pytest.approx(56.2062, abs=1e-3)


def test_events_recomputed_from_database_match_the_run(run):
    db, report, _ = run
    reopened = CloudDB(db.path)
    d = get_derived(reopened)
    assert len(d.events) == report["events"]


def test_coverage_has_footprints_and_answers_watched(run):
    db, _, _ = run
    cov = db.coverage()
    assert cov and all(c.footprint_wkt.startswith("POLYGON") or c.footprint_wkt.startswith("MULTIPOLYGON")
                       for c in cov)
    idx = CoverageIndex(cov)
    first = db.sightings()[0]
    assert idx.was_watched(first.x_m, first.y_m, first.t)          # an object was seen there, so it was in view
    assert not idx.was_watched(5000.0, 5000.0, first.t)             # 5 km away: never in view


def test_frame_lookup(run):
    db, _, _ = run
    fi = FrameIndex(db)
    recs = fi.frames_by_object("car", limit=3)
    assert recs and all(any(o["object_id"].startswith("car-") for o in r.objects) for r in recs)
    rec = fi.frame_at(frame_no=0)
    assert rec.description.startswith("Frame 0 (09:18:09): drone")      # the fixture starts mid-flight
    assert "of the start point" in rec.description and "zone" not in rec.description
    with_thumb = [r for r in fi.frames_by_time() if r.thumbnail]
    assert with_thumb and Path(with_thumb[0].thumbnail).exists()


def test_object_matching_and_where_text():
    assert object_matches("truck-blue-1", "trucks") and object_matches("truck-blue-1", "blue")
    assert object_matches("person-dark-1", "people") and not object_matches("person-dark-1", "vehicles")
    assert where_text(0.3, 0.2) == "at the start point"
    assert where_text(30.0, 30.0) == "42 m NE of the start point"
