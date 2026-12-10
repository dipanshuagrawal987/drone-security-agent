"""export_test_input on the fixture: frames + telemetry CSV out, and no box/class data anywhere."""
import importlib.util
from pathlib import Path

from src.edge.auair_source import AuairDataset
from src.edge.telemetry_csv import load_telemetry

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"

spec = importlib.util.spec_from_file_location("export_test_input", ROOT / "scripts" / "export_test_input.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def test_export_writes_frames_and_telemetry_only(tmp_path):
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    out = tmp_path / "demo"
    r = exporter.export(ds, SESSION, start=10, seconds=5, out=out)
    assert sorted(p.name for p in out.iterdir()) == ["frames", "telemetry.csv"]
    frames = sorted(p.name for p in (out / "frames").iterdir())
    assert r["frames"] == len(frames) == 26 and r["seconds"] == 5.0
    src = sorted(f.image_name for f in ds.iter_frames(SESSION, with_annotations=False))[10:36]
    assert frames == src
    assert (out / "frames" / frames[0]).read_bytes() == ds.read_image_bytes(frames[0])     # unchanged copies
    t = load_telemetry(out / "telemetry.csv", out / "frames")                              # valid input
    assert len(t.records) == 26 and 0 < t.records[0].altitude_m < 100                       # metres, not mm


def test_no_box_or_class_data_anywhere(tmp_path):
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    out = tmp_path / "demo"
    exporter.export(ds, SESSION, start=0, seconds=3, out=out)
    text = (out / "telemetry.csv").read_text(encoding="utf-8")
    assert text.splitlines()[0] == "image_name,time,lat,lon,altitude_m,heading_deg"
    for word in ("bbox", "class", "left", "top", "width", "height", "Car", "Human", "Truck", "Van"):
        assert word not in text, word
    for p in (out / "frames").iterdir():
        assert p.suffix == ".jpg"
        data = p.read_bytes()
        assert b"bbox" not in data and b'"class"' not in data


def test_windows_listing():
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    w = exporter.windows(ds, SESSION, min_s=10)
    assert w == [{"start": 0, "frames": 100, "seconds": 20, "time": "09:18:09", "altitude_m": w[0]["altitude_m"]}]
