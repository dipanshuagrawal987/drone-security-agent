"""Stage B vs Stage A comparison (BUILD_SPEC_V2 Section 5): object matching, colour stability and the
whole comparison on the fixture. Box-level precision and recall are in test_detector_eval.py."""
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.cloud.compare import colour_stability, compare_session, match_objects, to_markdown
from src.cloud.pipeline import read_edge_rows, run_session
from src.edge.auair_source import AuairDataset
from src.edge.class_mapping import map_auair
from src.models import Box, Detection, Sighting

FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"
T0 = datetime(2019, 8, 29, 9, 14)


def row(t, x, y, w, h, conf=1.0, frame=0, colour="white", oid=""):
    return {"frame_no": frame, "object_type": t, "colour": colour, "confidence": conf,
            "box_x": x, "box_y": y, "box_w": w, "box_h": h, "object_id": oid}


# -- 2. object matching ---------------------------------------------------------------------
def _track(oid, start_s, n, x=10.0, y=0.0):
    return [Sighting(object_id=oid, t=T0 + timedelta(seconds=start_s + i * 0.2), x_m=x, y_m=y) for i in range(n)]


def test_found_split_missed_judged_per_visit():
    a = _track("car-white-1", 0, 20) + _track("car-white-1", 60, 20, x=50)       # two visits of one A ID
    a += _track("person-dark-1", 0, 20, x=-10)                                    # never seen by B
    a += _track("car-red-1", 0, 20, x=30)
    b = _track("car-white-1", 0, 20, x=11) + _track("car-white-4", 60, 20, x=51)  # one B ID per visit: found
    b += _track("car-unknown-1", 0, 10, x=30) + _track("car-red-2", 2, 10, x=31)  # two B IDs in one visit: split
    b += _track("truck-blue-1", 0, 20, x=-100)                                    # matches nothing
    m = match_objects(a, b, drone_at={})
    per = m["per_a_object"]
    assert per["car-white-1"]["status"] == "found" and per["car-white-1"]["visits"] == 2
    assert per["person-dark-1"]["status"] == "missed"
    assert per["car-red-1"]["status"] == "split"
    assert (m["found"], m["split"], m["missed"]) == (1, 1, 1)
    assert m["b_objects_matching_no_a_object"] == 1
    assert m["median_position_gap_m"] == 1.0


def test_colour_must_be_equal_or_unknown():
    a = _track("car-white-1", 0, 20)
    assert match_objects(a, _track("car-red-1", 0, 20), {})["missed"] == 1
    assert match_objects(a, _track("car-unknown-1", 0, 20), {})["found"] == 1


# -- 3. colour stability --------------------------------------------------------------------
def test_colour_stability():
    rows = ([row("car", 0, 0, 1, 1, colour="white", oid="car-white-1")] * 6
            + [row("car", 0, 0, 1, 1, colour="unknown", oid="car-white-1")] * 3
            + [row("car", 0, 0, 1, 1, colour="grey", oid="car-white-1")]
            + [row("car", 0, 0, 1, 1, colour="red", oid="")])                    # not placed: ignored
    c = colour_stability(rows)
    o = c["per_object"]["car-white-1"]
    assert o["share_same_colour"] == 0.6 and o["share_unknown"] == 0.3
    assert o["share_same_among_known"] == pytest.approx(6 / 7, abs=1e-3)
    assert c["objects_with_80pct_known_agreement"] == 1 and c["share_unknown_overall"] == 0.3


# -- whole comparison on the fixture ---------------------------------------------------------
class HalfSizeLabels:
    """A stand-in 'YOLO' for the test: every label shrunk to half size around its centre
    (tight boxes inside loose labels). It looks the labels up by image name, so it works
    on frames read WITHOUT annotations, like Stage B."""
    name = "half_size_labels"
    needs_image = False

    def __init__(self, ds):
        self.lookup = {f.image_name: f.gt_boxes for f in ds.iter_frames(SESSION)}

    def detect(self, frame, image=None):
        out = []
        for g in self.lookup[frame.image_name]:
            t = map_auair(g.category)
            if t:
                b = g.box
                out.append(Detection(type=t, confidence=0.9,
                                     box=Box(x=b.x + b.w / 4, y=b.y + b.h / 4, w=b.w / 2, h=b.h / 2)))
        return out


@pytest.fixture(scope="module")
def compared(settings, tmp_path_factory):
    base = tmp_path_factory.mktemp("runs")
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    run_session(SESSION, "A", settings, ds, out_base=base, thumbnails=False)[0].close()
    run_session(SESSION, "B", settings, ds, out_base=base, thumbnails=False, detector=HalfSizeLabels(ds))[0].close()
    cal = {"pitch_deg": 80.0, "hfov_deg": 80.0, "calibration": {"parked_tracks_used": 4, "median_spread_m": 0.38,
                                                                "median_error_px": 15.6}}
    return compare_session(SESSION, base, cal), base


def test_edge_rows_saved_with_object_ids(compared):
    _, base = compared
    rows = read_edge_rows(base / SESSION / "A_annotated" / "edge_rows.csv.gz")
    assert len(rows) > 100 and any(r["object_id"] for r in rows)
    assert {"box_x", "colour", "confidence", "frame_no"} <= set(rows[0])


def test_fixture_comparison_shows_the_loose_label_effect(compared):
    r, _ = compared
    d = r["detector_accuracy"]
    assert d["iou50"]["overall"]["recall"] == 0.0                     # IoU 0.25 everywhere
    assert d["centre"]["overall"]["recall"] == 1.0 and d["centre"]["overall"]["precision"] == 1.0
    m = r["downstream"]["object_matching"]
    assert m["found"] + m["split"] >= m["a_objects"] - 1               # same objects, slightly different positions
    assert r["ground_position"]["median_b_minus_a_distance_from_drone_m"] >= 0   # tight boxes end higher: farther
    for key in ("detector", "downstream", "colour", "position"):
        assert r["interpretation"][key].endswith(".")
    md = to_markdown(r)
    assert md.count("## ") == 4 and "IoU >= 0.5 (spec)" in md
