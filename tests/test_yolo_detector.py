"""Stage B detector logic with a fake YOLO model: no GPU, no weights, no torch needed.

Checks the parts that are ours: COCO -> our types, boxes scaled back to the
original 1920 x 1080 frame, unknown classes ignored, the confidence passed
through, batching in the edge runner, and that annotations are never needed.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.edge.auair_source import AuairDataset
from src.edge.detector import YoloDetector
from src.edge.edge_runner import EdgeStats, run_edge

FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"
NAMES = {0: "person", 2: "car", 7: "truck", 16: "dog", 3: "motorcycle"}


class _T:
    """Minimal stand-in for a torch tensor row."""
    def __init__(self, vals):
        self.vals = vals

    def tolist(self):
        return list(self.vals)


def _box(cls, conf, x1, y1, x2, y2):
    return SimpleNamespace(cls=cls, conf=conf, xyxy=[_T([x1, y1, x2, y2])])


class FakeYolo:
    """Returns the same boxes (in the given image's pixels) for every image."""
    def __init__(self, boxes):
        self.boxes, self.calls = boxes, []

    def __call__(self, images, **kw):
        self.calls.append((len(images), kw))
        return [SimpleNamespace(boxes=self.boxes, names=NAMES) for _ in images]


def _frame(ds):
    return next(ds.iter_frames(SESSION, with_annotations=False))


@pytest.fixture(scope="module")
def ds():
    return AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")


def test_maps_classes_and_scales_boxes_to_original_frame(ds):
    frame = _frame(ds)
    assert frame.gt_boxes is None                          # Stage B never sees the annotations
    image = np.zeros((360, 640, 3), np.uint8)              # a 640 px copy of a 1920 px frame: scale 3
    fake = FakeYolo([_box(2, 0.81, 10, 20, 40, 35), _box(16, 0.9, 0, 0, 5, 5), _box(3, 0.4, 100, 100, 110, 120)])
    det = YoloDetector(model=fake, imgsz=640)
    out = det.detect(frame, image)
    assert [d.type for d in out] == ["car", "bike"]        # the dog is ignored
    car = out[0]
    assert car.confidence == pytest.approx(0.81)
    assert (car.box.x, car.box.y, car.box.w, car.box.h) == pytest.approx((30, 60, 90, 45))
    assert fake.calls[0][1]["conf"] == 0.30 and fake.calls[0][1]["iou"] == 0.5 and fake.calls[0][1]["imgsz"] == 640


def test_needs_the_image(ds):
    with pytest.raises(ValueError):
        YoloDetector(model=FakeYolo([])).detect(_frame(ds), None)


def test_edge_runner_sends_frames_in_batches(ds, settings):
    fake = FakeYolo([_box(0, 0.7, 300, 200, 310, 230)])
    det = YoloDetector(model=fake, batch_size=8)
    stats = EdgeStats()
    frames = list(ds.iter_frames(SESSION, end_index=20, with_annotations=False))
    batches = list(run_edge(frames, det, ds, settings=settings, stats=stats))
    assert [n for n, _ in fake.calls] == [8, 8, 4]         # 20 frames in batches of 8
    assert stats.frames_processed == 20 and stats.images_read == 20
    rows = [r for b in batches for r in b.rows]
    assert len(rows) == 20 and all(r.object_type == "person" and r.confidence == pytest.approx(0.7) for r in rows)
    assert [r.frame_no for r in rows] == list(range(20))   # still in time order
