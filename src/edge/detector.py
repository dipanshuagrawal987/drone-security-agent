"""Edge detectors: turn one AU-AIR frame into a list of detections.

Two interchangeable detectors, so the rest of the pipeline is identical in
both testing stages (BUILD_SPEC_V2 1.2):

  * GroundTruthDetector (Stage A): returns AU-AIR's hand-labelled boxes, as
    if the detector were perfect. This tests everything AFTER detection
    without detector mistakes mixed in.
  * YoloDetector (Stage B): runs a pre-trained YOLO nano model on the raw
    image. It never looks at the annotations. Finished in Phase 4; heavy
    packages are imported only when it is actually created, so the dashboard
    never needs them.

Both return Detection objects with our object types (see class_mapping.py)
and boxes in the frame's ORIGINAL pixel size. Colour is filled in later by
the edge runner, from the image, the same way for both stages.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from src.edge.auair_source import AuairFrame
from src.edge.class_mapping import drop_trailers_on_trucks, map_auair, map_coco
from src.models import Box, Detection


class GroundTruthDetector:
    """Stage A: the dataset's own labelled boxes, confidence 1.0."""

    name = "ground_truth"
    needs_image = False

    def detect(self, frame: AuairFrame, image: Optional[np.ndarray] = None) -> list[Detection]:
        if frame.gt_boxes is None:
            raise ValueError("GroundTruthDetector needs frames read with with_annotations=True")
        items = []
        for gt in frame.gt_boxes:
            obj_type = map_auair(gt.category)
            if obj_type is None:
                continue
            items.append((gt.category, Detection(type=obj_type, confidence=1.0, box=gt.box)))
        return drop_trailers_on_trucks(items)


class YoloDetector:
    """Stage B: pre-trained YOLO nano on the raw frame (finished in Phase 4).

    Needs the packages in requirements-local.txt. Reads ONLY the image, never
    the annotations.
    """

    name = "yolo"
    needs_image = True

    def __init__(self, weights: str, min_confidence: float = 0.30, nms_iou: float = 0.5,
                 device: str | None = None):
        from ultralytics import YOLO          # heavy import, only when actually used
        self.model = YOLO(weights)
        self.min_confidence = min_confidence
        self.nms_iou = nms_iou
        self.device = device

    def detect(self, frame: AuairFrame, image: Optional[np.ndarray] = None) -> list[Detection]:
        if image is None:
            raise ValueError("YoloDetector needs the frame image")
        # Boxes are reported in the ORIGINAL frame size, even if the image is smaller.
        sx = frame.image_width / image.shape[1]
        sy = frame.image_height / image.shape[0]
        result = self.model(image, conf=self.min_confidence, iou=self.nms_iou,
                            device=self.device, verbose=False)[0]
        items = []
        for b in result.boxes:
            label = result.names[int(b.cls)]
            obj_type = map_coco(label)
            if obj_type is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            items.append((label, Detection(type=obj_type, confidence=float(b.conf),
                                           box=Box(x=x1 * sx, y=y1 * sy,
                                                   w=(x2 - x1) * sx, h=(y2 - y1) * sy))))
        return drop_trailers_on_trucks(items)
