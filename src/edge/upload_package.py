"""Writes the run package on the laptop (BUILD_SPEC_V3 Section 4); read back by src/cloud/uploads.py.

Only raw facts leave the edge: detections (type, colour, confidence, box) with the frame
and time they belong to. Object IDs, positions on the ground, events and alerts are cloud
decisions, so they are NOT in the package. The thumbnails show the YOLO boxes with the
type and confidence only (no IDs).
"""
from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

from src.cloud.uploads import EDGE_ROW_COLUMNS
from src.edge.telemetry_csv import TelemetryRecord, write_telemetry
from src.models import EdgeAlarm, UploadRow

TYPE_COLOURS_BGR = {"person": (40, 40, 230), "car": (230, 160, 30), "van": (30, 200, 230),
                    "truck": (200, 60, 200), "bus": (60, 200, 60), "bike": (0, 140, 255)}
MAX_PACKAGE_MB = 10.0


def write_edge_rows(path: Path, rows: list[UploadRow]) -> None:
    """Raw facts, full precision (repr) so the cloud reasons on exactly what the edge saw."""
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(EDGE_ROW_COLUMNS)
        for r in sorted(rows, key=lambda r: (r.time, r.row_id)):
            b = r.box
            w.writerow([r.row_id, r.frame_no, r.time.isoformat(), r.object_type, r.colour, repr(r.confidence),
                        repr(b.x), repr(b.y), repr(b.w), repr(b.h)])


def write_alarms(path: Path, alarms: list[EdgeAlarm]) -> None:
    path.write_text("".join(a.model_dump_json() + "\n" for a in alarms), encoding="utf-8")


def write_normalised_telemetry(path: Path, records: list[TelemetryRecord], pitch_of) -> None:
    """The validated telemetry, with the camera pitch actually used filled in for every row."""
    filled = [TelemetryRecord(r.image_name, r.time, r.lat, r.lon, r.altitude_m, r.heading_deg,
                              camera_pitch_deg=pitch_of(i), interpolated=r.interpolated)
              for i, r in enumerate(records)]
    write_telemetry(path, filled, include_pitch=True)


def draw_detections(image, rows: list[UploadRow], frame_w: int, width_px: int, title: str,
                    numbered: bool = False):
    """Resize the frame to width_px and draw the boxes: type + confidence, or a number."""
    import cv2

    h, w = image.shape[:2]
    out = cv2.resize(image, (width_px, max(1, round(h * width_px / w))), interpolation=cv2.INTER_AREA)
    s = width_px / frame_w
    scale = 0.3 if width_px <= 400 else 0.55
    for k, r in enumerate(rows, 1):
        p1 = (int(r.box.x * s), int(r.box.y * s))
        p2 = (int((r.box.x + r.box.w) * s), int((r.box.y + r.box.h) * s))
        col = TYPE_COLOURS_BGR.get(r.object_type, (255, 255, 255))
        cv2.rectangle(out, p1, p2, col, 1 if width_px <= 400 else 2)
        label = str(k) if numbered else f"{r.object_type} {r.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x = min(p1[0], out.shape[1] - tw - 2)
        y = p1[1] - 2 if p1[1] - 2 >= 14 + th else min(p2[1] + th + 2, out.shape[0] - 2)
        cv2.rectangle(out, (x, y - th - 1), (x + tw + 1, y + 1), col, -1)
        cv2.putText(out, label, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 13 if width_px <= 400 else 22), (0, 0, 0), -1)
    cv2.putText(out, title, (3, 10 if width_px <= 400 else 16), cv2.FONT_HERSHEY_SIMPLEX, scale + 0.03,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def encode_jpeg(image, quality: int = 70) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode a JPEG")
    return buf.tobytes()


def write_thumbs(folder: Path, frames: list, rows: list[UploadRow], source, cap: int = 120,
                 width_px: int = 320) -> int:
    """Thumbnails of frames with detections, spread evenly across the run (at most `cap`)."""
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[r.frame_no].append(r)
    with_det = [f for f in frames if by_frame.get(f.seq)]
    if len(with_det) > cap:
        step = len(with_det) / cap
        with_det = [with_det[int(i * step)] for i in range(cap)]
    tdir = Path(folder) / "thumbs"
    tdir.mkdir(parents=True, exist_ok=True)
    index = {}
    for f in with_det:
        dets = by_frame[f.seq]
        img = draw_detections(source.read_image(f.image_name), dets, f.image_width, width_px,
                              f"{f.time:%H:%M:%S}  frame {f.seq}  {len(dets)} detected")
        name = f"f{f.seq:05d}.jpg"
        (tdir / name).write_bytes(encode_jpeg(img))
        index[str(f.seq)] = {"file": name, "time": f.time.isoformat(),
                             "reasons": [f"{len(dets)} detection(s): " + ", ".join(sorted({d.object_type for d in dets}))]}
    (tdir / "index.json").write_text(json.dumps(index, indent=0), encoding="utf-8")
    return len(index)


def folder_mb(folder: Path) -> float:
    return sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file()) / 1e6
