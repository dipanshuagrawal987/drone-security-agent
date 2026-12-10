"""FolderSource: frames + telemetry in, edge frames out; AU-AIR annotations are never opened."""
import builtins
import zipfile
from pathlib import Path

import pytest

from src.edge.auair_source import AuairDataset
from src.edge.edge_runner import EdgeStats, run_edge
from src.edge.folder_source import FolderSource, session_from_names
from src.edge.telemetry_csv import TelemetryRecord, load_telemetry, write_telemetry
from src.models import Box, Detection

FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"


@pytest.fixture()
def folder(tmp_path):
    """A frames folder + telemetry CSV built from the fixture (like export_test_input does)."""
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    recs = []
    for f in ds.iter_frames(SESSION, end_index=15, with_annotations=False):
        (frames_dir / f.image_name).write_bytes(ds.read_image_bytes(f.image_name))
        t = f.telemetry
        recs.append(TelemetryRecord(f.image_name, f.time, t.lat, t.lon, t.altitude_m, t.heading_deg))
    write_telemetry(tmp_path / "telemetry.csv", recs, include_pitch=False)
    return frames_dir, tmp_path / "telemetry.csv", recs


class OnePerson:
    name, needs_image = "fake", True

    def detect(self, frame, image=None):
        assert image is not None and frame.gt_boxes is None
        return [Detection(type="person", confidence=0.9, box=Box(x=100, y=100, w=30, h=60))]


@pytest.fixture()
def no_annotations(monkeypatch):
    """Make any attempt to open AU-AIR annotations fail loudly."""
    real_open, real_zip = builtins.open, zipfile.ZipFile

    def guarded_open(file, *a, **kw):
        if "annotations" in str(file):
            raise AssertionError(f"annotations opened: {file}")
        return real_open(file, *a, **kw)

    class GuardedZip(real_zip):
        def __init__(self, file, *a, **kw):
            if "annotations" in str(file):
                raise AssertionError(f"annotations zip opened: {file}")
            super().__init__(file, *a, **kw)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(zipfile, "ZipFile", GuardedZip)


def test_frames_matched_by_name_and_order(folder, settings, no_annotations):
    frames_dir, csv, recs = folder
    src = FolderSource(frames_dir, load_telemetry(csv, frames_dir), settings)
    frames = list(src.iter_frames())
    assert [f.image_name for f in frames] == [r.image_name for r in recs]
    assert [f.seq for f in frames] == list(range(15))
    assert all(f.gt_boxes is None for f in frames)
    assert frames[3].telemetry.lat == recs[3].lat and frames[3].time == recs[3].time
    assert (frames[0].image_width, frames[0].image_height) == (640, 360)        # the fixture's small copies
    assert frames[0].telemetry.state in ("hovering", "flying")


def test_edge_runs_on_a_folder_without_annotations(folder, settings, no_annotations):
    frames_dir, csv, _ = folder
    src = FolderSource(frames_dir, load_telemetry(csv, frames_dir), settings)
    stats = EdgeStats()
    batches = list(run_edge(src.iter_frames(), OnePerson(), src, settings=settings, stats=stats))
    rows = [r for b in batches for r in b.rows]
    assert stats.frames_processed == 15 and len(rows) == 15 and stats.images_read == 15
    assert rows[0].object_type == "person" and rows[0].drone_lat == src.records[0].lat


def test_pitch_comes_from_the_session_calibration_when_not_in_the_csv(folder, settings):
    frames_dir, csv, _ = folder
    src = FolderSource(frames_dir, load_telemetry(csv, frames_dir), settings)
    assert src.session == SESSION and src.pitch_of(0) == 80.0 and "calibrated" in src.pitch_source


def test_pitch_from_the_csv_wins(folder, settings, tmp_path):
    frames_dir, _, recs = folder
    for r in recs:
        r.camera_pitch_deg = 60.0
    csv = tmp_path / "with_pitch.csv"
    write_telemetry(csv, recs)
    src = FolderSource(frames_dir, load_telemetry(csv, frames_dir), settings)
    assert src.pitch_of(5) == 60.0 and src.pitch_source.startswith("telemetry file")


def test_session_from_names():
    assert session_from_names(["frame_20190829091111_x_0001410.jpg"]) == SESSION
    assert session_from_names(["IMG_0001.jpg"]) is None
    assert session_from_names(["frame_20190829091111_x_1.jpg", "frame_20190905142119_x_1.jpg"]) is None
