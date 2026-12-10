"""Maps detector class names to this project's six object types.

Two vocabularies come in:
  * AU-AIR's labels (Stage A, the hand-labelled boxes):
      Human, Car, Truck, Van, Motorbike, Bicycle, Bus, Trailer
  * COCO class names, which a pre-trained YOLO model outputs (Stage B):
      person, car, truck, bus, motorcycle, bicycle (COCO has no "van")

Both are mapped to: person, car, van, truck, bus, bike. Anything else (a COCO
"dog" or "traffic light") is ignored.

A trailer is mapped to "truck", but a trailer being pulled by a truck is one
vehicle, not two. So a trailer box that overlaps a truck box by IoU > 0.3 is
dropped (BUILD_SPEC_V2 4.2).
"""
from __future__ import annotations

from typing import Optional

from src.models import Box, Detection

AUAIR_TO_TYPE = {
    "human": "person",
    "car": "car",
    "van": "van",
    "truck": "truck",
    "trailer": "truck",
    "bus": "bus",
    "motorbike": "bike",
    "bicycle": "bike",
}

COCO_TO_TYPE = {
    "person": "person",
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "bike",
    "bicycle": "bike",
}

TRAILER_TRUCK_IOU = 0.3


def map_auair(category: str) -> Optional[str]:
    """AU-AIR label -> our type, or None if it is not one we track."""
    return AUAIR_TO_TYPE.get(category.strip().lower())


def map_coco(name: str) -> Optional[str]:
    """COCO / YOLO class name -> our type, or None if it is not one we track."""
    return COCO_TO_TYPE.get(name.strip().lower())


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes (0 = no overlap, 1 = identical)."""
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def drop_trailers_on_trucks(items: list[tuple[str, Detection]],
                            threshold: float = TRAILER_TRUCK_IOU) -> list[Detection]:
    """Remove trailer boxes that belong to a truck in the same frame.

    items: (source_label, detection) pairs, where source_label is the
    detector's own class name ("Trailer", "Truck", ...) and the detection
    already carries our mapped type. Only labels named "trailer" can be
    dropped, and only when they overlap a box labelled "truck".
    """
    trucks = [d.box for label, d in items if label.lower() == "truck" and d.box is not None]
    kept = []
    for label, det in items:
        if label.lower() == "trailer" and det.box is not None and \
                any(iou(det.box, t) > threshold for t in trucks):
            continue
        kept.append(det)
    return kept
