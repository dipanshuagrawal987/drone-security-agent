"""AU-AIR frame source: the dataset's quirks are read correctly (fixture only)."""
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.edge.auair_source import AuairDataset, parse_image_name

FIX = Path(__file__).parent / "fixtures" / "auair_mini"
RAW = json.loads((FIX / "annotations.json").read_text(encoding="utf-8"))
SESSION = "20190829091111"


@pytest.fixture(scope="module")
def ds():
    return AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")


def _raw_by_name():
    return {a["image_name"]: a for a in RAW["annotations"]}


def test_uses_fixture_not_real_zip(ds):
    assert ds.annotations_path == FIX / "annotations.json"
    assert ds.images_path.is_dir()


def test_frames_in_time_order_with_real_timestamps(ds):
    frames = list(ds.iter_frames(SESSION))
    assert len(frames) == 100
    assert all(a.time < b.time for a, b in zip(frames, frames[1:]))
    assert [f.seq for f in frames] == list(range(100))
    raw = _raw_by_name()[frames[0].image_name]
    t = raw["time"]
    start = datetime(t["year"], t["month"], t["day"], t["hour"], t["min"], t["sec"])
    assert frames[0].time == start + timedelta(milliseconds=t["ms"])
    assert frames[0].time.date().isoformat() == "2019-08-29"     # real date, not shifted


def test_key_typos_and_units(ds):
    raw = _raw_by_name()
    for f in ds.iter_frames(SESSION):
        r = raw[f.image_name]
        assert f.telemetry.lon == r["longtitude"]                  # misspelled key
        assert f.image_width == int(r["image_width:"])             # key ends with a colon
        assert f.telemetry.altitude_m == pytest.approx(r["altitude"] / 1000.0)    # mm -> m
        assert f.telemetry.heading_deg == pytest.approx(math.degrees(r["angle_psi"]) % 360)
        assert 0 <= f.telemetry.heading_deg < 360
        assert f.telemetry.vertical_speed_mps == pytest.approx(-r["linear_z"])     # down -> up
        assert f.telemetry.speed_mps == pytest.approx(math.hypot(r["linear_x"], r["linear_y"]))
    assert 5 < f.telemetry.altitude_m < 40                         # plausible metres


def test_boxes_and_categories(ds):
    f = next(ds.iter_frames(SESSION))
    raw = _raw_by_name()[f.image_name]
    assert len(f.gt_boxes) == len(raw["bbox"])
    b, r = f.gt_boxes[0], raw["bbox"][0]
    assert (b.box.x, b.box.y, b.box.w, b.box.h) == (r["left"], r["top"], r["width"], r["height"])
    assert b.category == RAW["categories"][r["class"]]


def test_hidden_annotations_for_stage_b(ds):
    assert all(f.gt_boxes is None for f in ds.iter_frames(SESSION, with_annotations=False))


def test_start_end_positions(ds):
    frames = list(ds.iter_frames(SESSION, start_index=10, end_index=15))
    assert [f.seq for f in frames] == [10, 11, 12, 13, 14]


def test_pitch_comes_from_setting(ds):
    f = next(ds.iter_frames(SESSION, pitch_deg=72.5))
    assert f.telemetry.pitch_deg == 72.5


def test_duplicates_dropped(tmp_path):
    items = RAW["annotations"][:5]
    dup_name = dict(items[1])                                       # exact copy of a frame
    dup_time = dict(items[2], image_name=items[2]["image_name"].replace("_x_", "_xx_"))  # same time
    data = dict(RAW, annotations=items + [dup_name, dup_time])
    p = tmp_path / "a.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    ds = AuairDataset(annotations=p, images=FIX / "images")
    assert ds.frame_count(SESSION) == 5
    assert ds.duplicates_dropped == {SESSION: 2}


def test_xx_segment_with_repeated_index_is_kept(tmp_path):
    """The real dataset restarts the index in an 'xx' segment later in the flight:
    same number, different frame. Both must be kept and ordered by time."""
    first = RAW["annotations"][0]
    later = json.loads(json.dumps(first))
    later["image_name"] = first["image_name"].replace("_x_", "_xx_")
    later["time"]["ms"] = first["time"]["ms"] + 1_000_000
    p = tmp_path / "a.json"
    p.write_text(json.dumps(dict(RAW, annotations=[later, first])), encoding="utf-8")
    frames = list(AuairDataset(annotations=p, images=FIX / "images").iter_frames(SESSION))
    assert [f.segment for f in frames] == ["x", "xx"]
    assert frames[0].frame_index == frames[1].frame_index
    assert frames[1].time - frames[0].time == timedelta(seconds=1000)


def test_parse_image_name():
    assert parse_image_name("frame_20190829091111_x_0001973.jpg") == ("20190829091111", "x", 1973)
    assert parse_image_name("frame_20190905091750_xx_0000766.jpg") == ("20190905091750", "xx", 766)
    with pytest.raises(ValueError):
        parse_image_name("not_a_frame.jpg")


def test_unknown_session_is_clear(ds):
    with pytest.raises(KeyError):
        next(ds.iter_frames("20000101000000"))


def test_reads_image_lazily(ds):
    f = next(ds.iter_frames(SESSION))
    img = ds.read_image(f.image_name)
    assert img.shape == (360, 640, 3)          # the fixture stores 640 px wide copies
