"""Edge detectors: turn one AU-AIR frame into a list of detections.

Two interchangeable detectors, so the rest of the pipeline is identical in
both testing stages (BUILD_SPEC_V2 1.2):

  * GroundTruthDetector (Stage A): returns AU-AIR's hand-labelled boxes, as
    if the detector were perfect. This tests everything AFTER detection
    without detector mistakes mixed in.
  * YoloDetector (Stage B): runs the pre-trained YOLO26 nano model on the
    raw image. It never looks at the annotations. Heavy packages (torch,
    ultralytics) are imported only when it is actually created, so the
    dashboard never needs them.

Both return Detection objects with our object types (see class_mapping.py)
and boxes in the frame's ORIGINAL pixel size. Colour is filled in later by
the edge runner, from the image, the same way for both stages.
"""
from __future__ import annotations

from pathlib import Path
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
    """Stage B: the pre-trained YOLO26 nano model (COCO classes) on the raw frame.

    Needs the packages in requirements-local.txt (torch with CUDA, ultralytics).
    Reads ONLY the image, never the annotations: frames are read with
    with_annotations=False in Stage B, and this class does not look at gt_boxes.

    device "auto" uses the GPU when CUDA is available and otherwise the CPU,
    and says so (`device_note`). Frames can be sent in small batches
    (`batch_size`, sized for a 4 GB GPU) through detect_batch().
    The weights file is downloaded once by ultralytics into `weights` (a
    folder ignored by git); it is never committed.
    """

    name = "yolo"
    needs_image = True

    def __init__(self, weights: str | Path = "models/yolo26n.pt", min_confidence: float = 0.30,
                 nms_iou: float = 0.5, imgsz: int = 640, batch_size: int = 8, device: str = "auto",
                 model=None):
        self.min_confidence = float(min_confidence)
        self.nms_iou = float(nms_iou)
        self.imgsz = int(imgsz)
        self.batch_size = max(1, int(batch_size))
        if model is not None:                      # tests inject a fake model
            self.model, self.device, self.device_note = model, "test", "test model"
            self.weights = "injected"
            return
        import torch                               # heavy imports, only when actually used
        from ultralytics import YOLO

        if device == "auto":
            if torch.cuda.is_available():
                self.device = 0
                self.device_note = f"GPU: {torch.cuda.get_device_name(0)}"
            else:
                self.device = "cpu"
                self.device_note = "CPU (CUDA not available, so YOLO runs on the CPU and is slower)"
        else:
            self.device = device
            self.device_note = str(device)
        path = Path(weights)
        if not path.is_absolute():
            from src.config import ROOT
            path = ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.weights = path.name
        self.model = YOLO(str(path))               # downloads the official weights on first use

    def _to_detections(self, frame: AuairFrame, image: np.ndarray, result) -> list[Detection]:
        # Boxes are reported in the ORIGINAL frame size, even if the image is smaller.
        sx = frame.image_width / image.shape[1]
        sy = frame.image_height / image.shape[0]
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

    def detect_batch(self, frames: list[AuairFrame], images: list[np.ndarray]) -> list[list[Detection]]:
        if any(im is None for im in images):
            raise ValueError("YoloDetector needs the frame images")
        results = self.model(images, conf=self.min_confidence, iou=self.nms_iou, imgsz=self.imgsz,
                             device=self.device, verbose=False)
        return [self._to_detections(f, im, r) for f, im, r in zip(frames, images, results)]

    def detect(self, frame: AuairFrame, image: Optional[np.ndarray] = None) -> list[Detection]:
        if image is None:
            raise ValueError("YoloDetector needs the frame image")
        return self.detect_batch([frame], [image])[0]


def yolo_from_settings(settings: dict) -> YoloDetector:
    y = settings["yolo"]
    return YoloDetector(weights=y["weights"], min_confidence=y["min_confidence"], nms_iou=y["nms_iou"],
                        imgsz=y["imgsz"], batch_size=y["batch_size"], device=y["device"])
