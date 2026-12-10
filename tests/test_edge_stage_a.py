"""Stage A edge on the AU-AIR fixture: ground-truth boxes -> upload rows with colour."""
from pathlib import Path

import pytest

from src.edge.auair_source import AuairDataset
from src.edge.class_mapping import map_auair
from src.edge.colour import BUCKETS
from src.edge.detector import GroundTruthDetector
from src.edge.edge_runner import EdgeStats, run_edge

FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"


@pytest.fixture(scope="module")
def ds():
    return AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")


@pytest.fixture(scope="module")
def run(ds):
    stats = EdgeStats()
    batches = list(run_edge(ds.iter_frames(SESSION), GroundTruthDetector(), ds, stats=stats))
    return batches, stats


def test_every_frame_sends_telemetry(run):
    batches, stats = run
    assert stats.frames_processed == 100
    assert sum(len(b.telemetry) for b in batches) == 100


def test_one_row_per_labelled_object(ds, run):
    batches, stats = run
    expected = sum(1 for f in ds.iter_frames(SESSION) for b in f.gt_boxes if map_auair(b.category))
    rows = [r for b in batches for r in b.rows]
    assert len(rows) == expected == stats.detections == stats.rows_sent
    assert len({r.row_id for r in rows}) == len(rows)


def test_rows_carry_only_sensed_facts(ds, run):
    batches, _ = run
    frames = {f.seq: f for f in ds.iter_frames(SESSION)}
    for row in (r for b in batches for r in b.rows):
        f = frames[row.frame_no]
        assert row.time == f.time
        assert (row.drone_lat, row.drone_lon) == (f.telemetry.lat, f.telemetry.lon)
        assert row.altitude_m == f.telemetry.altitude_m
        assert row.colour in BUCKETS
        assert row.confidence == 1.0
        assert row.box is not None
        if row.object_type == "person":
            assert row.colour in ("dark", "light", "unknown")


def test_colour_is_read_for_most_people(run):
    """On real footage, clothing brightness is usually clear enough to report."""
    batches, _ = run
    people = [r for b in batches for r in b.rows if r.object_type == "person"]
    assert people
    assert sum(r.colour != "unknown" for r in people) / len(people) > 0.5


def test_frame_step(ds):
    stats = EdgeStats()
    list(run_edge(ds.iter_frames(SESSION), GroundTruthDetector(), ds, stats=stats, frame_step=5))
    assert stats.frames_seen == 100 and stats.frames_processed == 20
