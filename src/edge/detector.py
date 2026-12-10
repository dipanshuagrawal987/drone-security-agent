"""Edge detector: turns one frame into a list of detections.

Three modes:
  * structured (default): the simulated frame already carries detector output
    (what YOLO-nano would produce), so we just validate it.
  * text-only: a typed frame like "Frame 1: blue truck at gate" is parsed.
  * real video (optional): YoloDetector, used only by scripts/yolo_offline.py.
    It is imported lazily so the deployed app never needs heavy ML packages.
"""
from __future__ import annotations

from src.config import get_settings
from src.edge import text_parser
from src.models import Box, Detection


def detect(frame: dict, min_confidence: float | None = None) -> list[Detection]:
    if min_confidence is None:
        min_confidence = float(get_settings()["detector"]["min_confidence"])
    if "detections" in frame:
        dets = []
        for d in frame["detections"]:
            box = Box(**d["box"]) if d.get("box") else None
            det = Detection(type=d["type"], colour=d.get("colour", "unknown"),
                            confidence=float(d.get("confidence", 1.0)),
                            colour_confidence=float(d.get("colour_confidence", 1.0)),
                            box=box, landmark_position=d.get("landmark_position"))
            if det.confidence >= min_confidence:
                dets.append(det)
        return dets
    return text_parser.parse(frame.get("text", ""))


class YoloDetector:
    """Adapter for a real YOLO model (optional, local only).

    Requires `pip install -r requirements-video.txt`. Maps COCO class names to
    our object types and returns Detection objects with pixel boxes.
    """
    COCO_TO_TYPE = {"car": "car", "truck": "truck", "bus": "bus", "motorcycle": "bike",
                    "bicycle": "bike", "person": "person"}

    def __init__(self, weights: str = "yolov8n.pt", min_confidence: float = 0.35):
        from ultralytics import YOLO          # heavy import, only when actually used
        self.model = YOLO(weights)
        self.min_confidence = min_confidence

    def detect_image(self, image_bgr) -> list[tuple[Detection, tuple[int, int, int, int]]]:
        result = self.model(image_bgr, verbose=False)[0]
        out = []
        for box in result.boxes:
            name = result.names[int(box.cls)]
            conf = float(box.conf)
            if name not in self.COCO_TO_TYPE or conf < self.min_confidence:
                continue
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            det = Detection(type=self.COCO_TO_TYPE[name], confidence=conf,
                            box=Box(x=x1, y=y1, w=x2 - x1, h=y2 - y1))
            out.append((det, (x1, y1, x2, y2)))
        return out
