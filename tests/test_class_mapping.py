"""AU-AIR and COCO classes map to our six types; a trailer on a truck is one vehicle."""
from datetime import datetime

import pytest

from src.edge.auair_source import AuairFrame, GtBox
from src.edge.class_mapping import drop_trailers_on_trucks, iou, map_auair, map_coco
from src.edge.detector import GroundTruthDetector
from src.models import Box, Detection, Telemetry


@pytest.mark.parametrize("label,expected", [
    ("Human", "person"), ("Car", "car"), ("Truck", "truck"), ("Van", "van"),
    ("Motorbike", "bike"), ("Bicycle", "bike"), ("Bus", "bus"), ("Trailer", "truck"),
    ("car", "car"), ("Boat", None),
])
def test_auair_mapping(label, expected):
    assert map_auair(label) == expected


@pytest.mark.parametrize("label,expected", [
    ("person", "person"), ("car", "car"), ("truck", "truck"), ("bus", "bus"),
    ("motorcycle", "bike"), ("bicycle", "bike"), ("dog", None), ("traffic light", None),
    ("van", None),            # COCO has no van class
])
def test_coco_mapping(label, expected):
    assert map_coco(label) == expected


def test_iou():
    a = Box(x=0, y=0, w=10, h=10)
    assert iou(a, a) == 1.0
    assert iou(a, Box(x=20, y=20, w=5, h=5)) == 0.0
    assert iou(a, Box(x=5, y=0, w=10, h=10)) == pytest.approx(50 / 150)


def _det(t, x, y, w, h):
    return Detection(type=t, box=Box(x=x, y=y, w=w, h=h))


def test_trailer_on_truck_dropped():
    truck = ("Truck", _det("truck", 100, 100, 200, 80))
    trailer = ("Trailer", _det("truck", 150, 100, 200, 80))     # IoU = 0.6 with the truck
    kept = drop_trailers_on_trucks([truck, trailer])
    assert kept == [truck[1]]


def test_lone_trailer_kept_as_truck():
    trailer = ("Trailer", _det("truck", 600, 100, 200, 80))
    truck = ("Truck", _det("truck", 100, 100, 200, 80))         # far away
    kept = drop_trailers_on_trucks([truck, trailer])
    assert len(kept) == 2 and all(d.type == "truck" for d in kept)


def test_trailer_overlapping_a_car_is_kept():
    car = ("Car", _det("car", 100, 100, 200, 80))
    trailer = ("Trailer", _det("truck", 120, 100, 200, 80))
    assert len(drop_trailers_on_trucks([car, trailer])) == 2


def _frame(boxes):
    t = datetime(2019, 8, 29, 9, 18)
    return AuairFrame(session="20190829091111", segment="x", frame_index=1, seq=0, time=t,
                      image_name="frame_20190829091111_x_0000001.jpg", image_width=1920, image_height=1080,
                      telemetry=Telemetry(time=t, lat=56.2, lon=10.18, altitude_m=20, heading_deg=0,
                                          pitch_deg=60),
                      gt_boxes=boxes)


def test_ground_truth_detector_maps_and_dedups():
    frame = _frame([
        GtBox(category="Human", box=Box(x=10, y=10, w=30, h=60)),
        GtBox(category="Truck", box=Box(x=100, y=100, w=200, h=80)),
        GtBox(category="Trailer", box=Box(x=150, y=100, w=200, h=80)),
        GtBox(category="Boat", box=Box(x=500, y=500, w=50, h=50)),
    ])
    dets = GroundTruthDetector().detect(frame)
    assert [d.type for d in dets] == ["person", "truck"]
    assert all(d.confidence == 1.0 for d in dets)


def test_ground_truth_detector_refuses_hidden_annotations():
    with pytest.raises(ValueError):
        GroundTruthDetector().detect(_frame(None))
