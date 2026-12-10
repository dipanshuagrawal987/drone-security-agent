"""Detector evaluation on hand-made boxes: IoU, matching, precision and recall (BUILD_SPEC_V2 Sections 5 and 8)."""
import pytest

from src.cloud.compare import band_of, detector_accuracy, match_frame
from src.edge.class_mapping import iou
from src.models import Box


def row(t, x, y, w, h, conf=1.0, frame=0, colour="white", oid=""):
    return {"frame_no": frame, "object_type": t, "colour": colour, "confidence": conf,
            "box_x": x, "box_y": y, "box_w": w, "box_h": h, "object_id": oid}


@pytest.mark.parametrize("a, b, expected", [
    ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),           # identical
    ((0, 0, 10, 10), (5, 0, 10, 10), 50 / 150),      # half overlap: 50 shared of 150 total
    ((0, 0, 10, 10), (20, 20, 5, 5), 0.0),           # apart
    ((0, 0, 20, 20), (5, 5, 10, 10), 100 / 400),     # small box inside a big one
])
def test_iou_by_hand(a, b, expected):
    assert iou(Box(x=a[0], y=a[1], w=a[2], h=a[3]), Box(x=b[0], y=b[1], w=b[2], h=b[3])) == pytest.approx(expected)


def test_iou_threshold_is_inclusive():
    label = [row("car", 0, 0, 100, 100)]
    exactly_half = [row("car", 0, 0, 100, 50)]       # IoU 5000 / 10000 = 0.5
    assert match_frame(label, exactly_half, "iou50") == [(0, 0)]


def test_height_bands():
    assert band_of(9.9) == "under 10 m" and band_of(10.0) == "10-20 m" and band_of(20.0) == "over 20 m"


def test_no_boxes_gives_no_division_by_zero():
    d = detector_accuracy([], [], altitude={0: 15.0})
    assert d["iou50"]["overall"]["precision"] is None and d["iou50"]["overall"]["recall"] is None


def test_precision_and_recall_by_hand_over_several_frames():
    # 4 labels over 2 frames; YOLO: 2 right, 1 wrong place, 1 wrong type.
    labels = [row("car", 0, 0, 100, 50, frame=0), row("car", 200, 0, 100, 50, frame=0),
              row("person", 0, 300, 20, 40, frame=1), row("truck", 400, 400, 120, 60, frame=1)]
    preds = [row("car", 0, 0, 100, 50, frame=0), row("car", 900, 900, 100, 50, frame=0),
             row("person", 0, 300, 20, 40, frame=1), row("car", 400, 400, 120, 60, frame=1)]
    o = detector_accuracy(labels, preds, altitude={0: 15.0, 1: 15.0})["iou50"]["overall"]
    assert (o["labels"], o["yolo_boxes"], o["matched"]) == (4, 4, 2)
    assert o["precision"] == 0.5 and o["recall"] == 0.5
    anyv = detector_accuracy(labels, preds, altitude={0: 15.0, 1: 15.0})["iou50_any_vehicle"]["overall"]
    assert anyv["matched"] == 3                     # the car-on-a-truck counts when any vehicle type is allowed


def test_tight_box_inside_loose_label_counts_only_with_centre_rule():
    label = [row("car", 100, 100, 200, 100)]
    tight = [row("car", 150, 125, 100, 50, conf=0.8)]           # half size, same centre: IoU 0.25
    assert match_frame(label, tight, "iou50") == []
    assert match_frame(label, tight, "centre") == [(0, 0)]


def test_type_must_match_unless_any_vehicle():
    label = [row("van", 0, 0, 100, 50)]
    pred = [row("car", 0, 0, 100, 50, conf=0.9)]
    assert match_frame(label, pred, "iou50") == []
    assert match_frame(label, pred, "iou50", any_vehicle=True) == [(0, 0)]
    assert match_frame([row("person", 0, 0, 100, 50)], pred, "iou50", any_vehicle=True) == []


def test_matching_is_one_to_one_most_confident_first():
    label = [row("car", 0, 0, 100, 50)]
    preds = [row("car", 2, 0, 100, 50, conf=0.4), row("car", 0, 0, 100, 50, conf=0.9)]
    assert match_frame(label, preds, "iou50") == [(0, 1)]       # the 0.9 box wins; the 0.4 box is a false positive


def test_precision_recall_by_type_and_height():
    labels = [row("car", 0, 0, 100, 50, frame=0), row("person", 300, 300, 20, 40, frame=0),
              row("car", 0, 0, 100, 50, frame=1)]
    preds = [row("car", 0, 0, 100, 50, frame=0), row("truck", 500, 500, 80, 40, frame=1)]
    d = detector_accuracy(labels, preds, altitude={0: 15.0, 1: 25.0})
    o = d["iou50"]["overall"]
    assert (o["labels"], o["yolo_boxes"], o["matched"]) == (3, 2, 1)
    assert o["precision"] == 0.5 and o["recall"] == pytest.approx(0.333, abs=1e-3)
    assert d["iou50"]["by_type"]["car"]["recall"] == 0.5 and d["iou50"]["by_type"]["person"]["recall"] == 0.0
    assert d["iou50"]["by_type"]["truck"]["precision"] == 0.0
    assert d["iou50"]["by_height"]["10-20 m"]["recall"] == 0.5 and d["iou50"]["by_height"]["over 20 m"]["recall"] == 0.0
    assert d["frames_by_band"] == {"10-20 m": 1, "over 20 m": 1}


