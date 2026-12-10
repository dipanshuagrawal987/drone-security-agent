"""run_cloud on edge rows that went through the upload package gives the same objects, events and
alerts as the existing Stage pipeline on the same input (BUILD_SPEC_V3 Section 8)."""
from pathlib import Path

import pytest

from conftest import FIX, SESSION
from src.cloud.camera import CameraModel
from src.cloud.derived import get_derived
from src.cloud.pipeline import run_session
from src.cloud.reasoning import run_cloud
from src.cloud.uploads import load_run
from src.config import session_config
from src.edge.auair_source import AuairDataset
from src.edge.backup_rule import BackupRule
from src.edge.detector import GroundTruthDetector
from src.edge.edge_runner import run_edge
from src.edge.telemetry_csv import TelemetryRecord
from src.edge.upload_package import write_alarms, write_edge_rows, write_normalised_telemetry


@pytest.fixture(scope="module")
def both(tmp_path_factory, settings):
    tmp = tmp_path_factory.mktemp("run_cloud")
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    sc = session_config(SESSION)
    # The existing pipeline (Stage A on the fixture).
    db_stage, report = run_session(SESSION, "A", settings, ds, out_base=tmp / "runs", thumbnails=False)
    # The same edge output, written as an upload package and read back by the cloud side.
    frames = list(ds.iter_frames(SESSION, pitch_deg=sc["pitch_deg"]))
    cam = CameraModel(1920, 1080, sc["hfov_deg"], settings["camera"]["max_range_m"])
    batches = list(run_edge(frames, GroundTruthDetector(), ds, settings=settings,
                            backup=BackupRule(settings, sc["reference_point"], cam)))
    pkg = tmp / "uploads" / "same_input"
    pkg.mkdir(parents=True)
    write_edge_rows(pkg / "edge_rows.csv.gz", [r for b in batches for r in b.rows])
    write_alarms(pkg / "edge_alarms.jsonl", [a for b in batches for a in b.alarms])
    recs = [TelemetryRecord(f.image_name, f.time, f.telemetry.lat, f.telemetry.lon, f.telemetry.altitude_m,
                            f.telemetry.heading_deg) for f in frames]
    write_normalised_telemetry(pkg / "telemetry.csv", recs, lambda i: sc["pitch_deg"])
    run = load_run(pkg, settings)
    db_cloud = run_cloud(run.rows, run.telemetry, settings, out_dir=tmp / "cloud", origin=sc["reference_point"],
                         hfov_deg=sc["hfov_deg"], edge_alarms=run.alarms)
    return db_stage, db_cloud, report, run


def test_same_objects_and_sightings(both):
    db_stage, db_cloud, report, _ = both
    q = "SELECT object_id, t, x_m, y_m FROM sightings ORDER BY t, object_id"
    assert db_stage.query(q) == db_cloud.query(q)
    assert db_cloud.object_ids() == db_stage.object_ids() and len(db_cloud.object_ids()) == report["objects"]


def test_same_events_and_alerts(both):
    db_stage, db_cloud, report, _ = both
    ev_s = [e.model_dump() for e in get_derived(db_stage).events]
    ev_c = [e.model_dump() for e in get_derived(db_cloud).events]
    assert ev_s == ev_c and len(ev_c) == report["events"]
    q = "SELECT t, object_id, rule_id, severity, message, reason FROM alerts ORDER BY t, rule_id, object_id"
    assert db_stage.query(q) == db_cloud.query(q)


def test_default_origin_is_the_first_telemetry_row(both, settings, tmp_path):
    _, _, _, run = both
    db = run_cloud(run.rows, run.telemetry, settings, out_dir=tmp_path)
    ref = db.get_meta("reference_point")
    assert (ref["lat"], ref["lon"]) == (run.telemetry[0].lat, run.telemetry[0].lon)
    assert db.reason_seconds > 0 and db.get_meta("edge_rows") == len(run.rows)
    assert (tmp_path / "track.json").exists() and get_derived(db).track
