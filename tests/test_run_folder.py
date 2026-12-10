"""The edge part of run_folder.py on a fixture folder, with a stand-in detector (no GPU)."""
import gzip
import json
from pathlib import Path

import pytest

from src.cloud.uploads import list_runs, load_run, manifest_hash
from src.edge.auair_source import AuairDataset
from src.edge.folder_run import check_size, clean_name, default_name, sense, validate, write_manifest
from src.edge.telemetry_csv import TelemetryRecord, write_telemetry
from src.models import Box, Detection

FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"


class LabelsAsDetector:
    """Stand-in 'YOLO': the fixture's labelled boxes for each image (looked up by name)."""
    name, needs_image, weights, device_note = "yolo-standin", True, "standin.pt", "test"

    def __init__(self):
        ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
        from src.edge.class_mapping import map_auair
        self.lookup = {f.image_name: [(map_auair(g.category), g.box) for g in f.gt_boxes]
                       for f in ds.iter_frames(SESSION)}

    def detect(self, frame, image=None):
        assert image is not None and frame.gt_boxes is None
        return [Detection(type=t, confidence=0.8, box=b) for t, b in self.lookup[frame.image_name] if t]


@pytest.fixture(scope="module")
def made(tmp_path_factory, settings):
    tmp = tmp_path_factory.mktemp("folder_run")
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    frames_dir = tmp / "demo" / "frames"
    frames_dir.mkdir(parents=True)
    recs = []
    for f in ds.iter_frames(SESSION, with_annotations=False):
        (frames_dir / f.image_name).write_bytes(ds.read_image_bytes(f.image_name))
        t = f.telemetry
        recs.append(TelemetryRecord(f.image_name, f.time, t.lat, t.lon, t.altitude_m, t.heading_deg))
    csv = tmp / "demo" / "telemetry.csv"
    write_telemetry(csv, recs, include_pitch=False)
    pkg = tmp / "uploads" / "demo_run"
    tel = validate(frames_dir, csv, show=False)
    sensed = sense(frames_dir, tel, pkg, settings, detector=LabelsAsDetector(), show=False)
    manifest = write_manifest(pkg, "demo_run", frames_dir, csv, tel, sensed)
    return pkg, manifest, sensed, tmp


def test_package_files_and_manifest(made, settings):
    pkg, manifest, sensed, _ = made
    names = sorted(p.name for p in pkg.iterdir())
    assert names == ["edge_alarms.jsonl", "edge_rows.csv.gz", "manifest.json", "telemetry.csv", "thumbs"]
    assert manifest["input"]["frame_count"] == 100 and manifest["input"]["telemetry_file"] == "telemetry.csv"
    assert manifest["detector"]["model"] == "standin.pt" and manifest["camera"]["pitch_deg"] == 80.0
    assert manifest["edge"]["detections"] == len(sensed["rows"]) > 100
    assert 0 < manifest["thumbnails"] <= settings["upload"]["thumbs_cap"]
    ok, size = check_size(pkg, settings)
    assert ok, size


def test_edge_rows_are_raw_facts_without_object_ids(made):
    pkg, _, sensed, _ = made
    with gzip.open(pkg / "edge_rows.csv.gz", "rt", encoding="utf-8") as fh:
        header = fh.readline().strip().split(",")
    assert header == ["row_id", "frame_no", "time", "object_type", "colour", "confidence",
                      "box_x", "box_y", "box_w", "box_h"]
    assert "object_id" not in header


def test_the_cloud_reads_back_exactly_what_the_edge_saw(made, settings):
    pkg, _, sensed, _ = made
    run = load_run(pkg, settings)
    assert len(run.rows) == len(sensed["rows"])
    a = sorted(sensed["rows"], key=lambda r: r.row_id)
    b = sorted(run.rows, key=lambda r: r.row_id)
    for x, y in zip(a, b):
        assert (x.row_id, x.frame_no, x.time, x.object_type, x.colour, x.confidence, x.box) == \
               (y.row_id, y.frame_no, y.time, y.object_type, y.colour, y.confidence, y.box)
        assert (x.drone_lat, x.drone_lon, x.altitude_m, x.heading_deg, x.pitch_deg) == \
               (y.drone_lat, y.drone_lon, y.altitude_m, y.heading_deg, y.pitch_deg)
    assert run.origin["lat"] == run.telemetry[0].lat


def test_run_listing_and_hash(made):
    pkg, _, _, tmp = made
    runs = list_runs(tmp / "uploads")
    assert [r["name"] for r in runs] == ["demo_run"]
    h = manifest_hash(pkg)
    assert h == manifest_hash(pkg) and len(h) == 16


def test_thumbnail_index(made):
    pkg, manifest, _, _ = made
    idx = json.loads((pkg / "thumbs" / "index.json").read_text(encoding="utf-8"))
    assert len(idx) == manifest["thumbnails"]
    first = next(iter(idx.values()))
    assert (pkg / "thumbs" / first["file"]).exists() and "detection" in first["reasons"][0]


def test_names():
    assert clean_name("gate demo/1!") == "gate_demo_1"
    assert default_name(Path("test_inputs/gate_demo/frames")).startswith("gate_demo_")
