"""Reads the AU-AIR real drone dataset: frames, telemetry and labelled boxes.

AU-AIR (Bozcan & Kayacan, ICRA 2020) is real drone footage of public roads,
recorded with a Parrot Bebop 2. Every frame comes with the drone's telemetry
(GPS, altitude, attitude, velocity) and hand-labelled boxes for people and
vehicles. That combination is why it was chosen for this project.

This module is the edge's "camera": it yields one AuairFrame per video frame,
in time order. It reads the two zip files directly (the image zip is 2.3 GB,
so it is never unzipped) and only decodes a JPEG when someone actually asks
for the pixels (colour reading, YOLO, thumbnails).

Quirks of the annotation file, handled here so nothing else has to care:
  * the width key really is "image_width:" (with a colon)
  * longitude is spelled "longtitude"
  * altitude is in MILLIMETRES
  * angle_phi / angle_theta / angle_psi are roll / pitch / yaw in RADIANS.
    Yaw 0 = north, clockwise (the Bebop uses a north-east-down frame; this
    was checked: the velocity direction matches the GPS track within ~3 deg)
  * linear_x / linear_y / linear_z are velocities north / east / DOWN in m/s
  * time: hour/min/sec are the SESSION START (same for every frame of a
    session); ms is the offset from that start. Frame time = start + ms.
  * file names are frame_<session>_<segment>_<index>.jpg. Four sessions have
    a second segment "xx" whose index counter restarted ~1,067 s into the
    flight, so the same index appears twice with DIFFERENT frames. Frames are
    therefore identified by their file name and ordered by time, never by
    index alone. Only true duplicates (same file name, or the same time
    twice in one session) are dropped; the real data contains none.
  * the camera gimbal pitch is not recorded at all; it comes from settings
    (and from Phase 2 on, from the per-session calibration).
"""
from __future__ import annotations

import json
import math
import zipfile
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from pydantic import BaseModel

from src.config import ROOT, get_settings
from src.models import Box, Telemetry

# Used only if the annotation file has no "categories" list.
DEFAULT_CATEGORIES = ["Human", "Car", "Truck", "Van", "Motorbike", "Bicycle", "Bus", "Trailer"]


class GtBox(BaseModel):
    """One hand-labelled box from AU-AIR (ground truth)."""
    category: str      # AU-AIR class name, e.g. "Car" (mapped to our types elsewhere)
    box: Box           # pixels in the ORIGINAL frame size, top-left corner + size


class AuairFrame(BaseModel):
    """One video frame with everything the edge knows about it."""
    session: str
    segment: str                  # "x" (main) or "xx" (continuation; see module notes)
    frame_index: int              # the number in the file name
    seq: int                      # position in time order within the session (0, 1, 2, ...)
    time: datetime                # real time: session start + ms offset
    image_name: str
    image_width: int              # size the boxes refer to (1920 x 1080 in AU-AIR)
    image_height: int
    telemetry: Telemetry
    gt_boxes: Optional[list[GtBox]] = None   # None when annotations are hidden (Stage B)


def parse_image_name(name: str) -> tuple[str, str, int]:
    """'frame_20190829091111_x_0001973.jpg' -> ('20190829091111', 'x', 1973)."""
    stem = Path(name).stem
    parts = stem.split("_")
    if len(parts) != 4 or parts[0] != "frame":
        raise ValueError(f"unexpected AU-AIR image name: {name}")
    return parts[1], parts[2], int(parts[3])


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@lru_cache(maxsize=4)
def _load_annotation_file(path: str) -> dict:
    """The whole annotation JSON (about 32k items; a few seconds, done once)."""
    p = Path(path)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            member = next(n for n in z.namelist() if n.endswith(".json"))
            return json.loads(z.read(member))
    return json.loads(p.read_text(encoding="utf-8"))


def _frame_time(item: dict) -> datetime:
    t = item["time"]
    start = datetime(int(t["year"]), int(t["month"]), int(t["day"]),
                     int(t["hour"]), int(t["min"]), int(t["sec"]))
    return start + timedelta(milliseconds=float(t["ms"]))


class AuairDataset:
    """Access to one copy of AU-AIR (the real zips, or the small test fixture).

    annotations: path to annotations.json, or to a zip that contains it
    images:      path to the image zip (members under images/), or to a folder of JPEGs
    """

    def __init__(self, annotations: str | Path | None = None, images: str | Path | None = None,
                 settings: dict | None = None):
        self.settings = settings or get_settings()
        a = self.settings["auair"]
        self.annotations_path = _resolve(annotations or a["annotations_zip"])
        self.images_path = _resolve(images or a["data_zip"])
        self._zip: zipfile.ZipFile | None = None
        self._sessions: dict[str, list[dict]] | None = None
        self.categories: list[str] = DEFAULT_CATEGORIES
        self.duplicates_dropped: dict[str, int] = {}

    # -- annotations -----------------------------------------------------------
    def _index(self) -> dict[str, list[dict]]:
        """Group the raw items by session, drop true duplicates, sort by time."""
        if self._sessions is not None:
            return self._sessions
        data = _load_annotation_file(str(self.annotations_path))
        self.categories = list(data.get("categories") or DEFAULT_CATEGORIES)
        by_session: dict[str, list[dict]] = {}
        seen_names: set[str] = set()
        seen_times: set[tuple[str, float]] = set()
        for item in data["annotations"]:
            session, _, _ = parse_image_name(item["image_name"])
            time_key = (session, float(item["time"]["ms"]))
            if item["image_name"] in seen_names or time_key in seen_times:
                self.duplicates_dropped[session] = self.duplicates_dropped.get(session, 0) + 1
                continue
            seen_names.add(item["image_name"])
            seen_times.add(time_key)
            by_session.setdefault(session, []).append(item)
        for items in by_session.values():
            items.sort(key=lambda it: float(it["time"]["ms"]))
        self._sessions = by_session
        return by_session

    def sessions(self) -> list[str]:
        return sorted(self._index())

    def frame_count(self, session: str) -> int:
        return len(self._index().get(session, []))

    def _to_frame(self, item: dict, seq: int, with_annotations: bool, pitch_deg: float) -> AuairFrame:
        session, segment, index = parse_image_name(item["image_name"])
        t = _frame_time(item)
        vn, ve, vd = (float(item.get(k, 0.0)) for k in ("linear_x", "linear_y", "linear_z"))
        speed = math.hypot(vn, ve)
        hover_max = float(self.settings["auair"]["hovering_max_speed_mps"])
        telemetry = Telemetry(
            time=t,
            lat=float(item["latitude"]),
            lon=float(item["longtitude"]),                       # sic: misspelled in the file
            altitude_m=float(item["altitude"]) / 1000.0,          # millimetres -> metres
            heading_deg=math.degrees(float(item["angle_psi"])) % 360.0,
            pitch_deg=pitch_deg,
            state="hovering" if speed < hover_max else "flying",
            body_roll_deg=math.degrees(float(item["angle_phi"])),
            body_pitch_deg=math.degrees(float(item["angle_theta"])),
            speed_mps=speed,
            vertical_speed_mps=-vd,                               # down-positive -> climb-positive
        )
        boxes = None
        if with_annotations:
            boxes = []
            for b in item.get("bbox", []):
                cls = int(b["class"])
                name = self.categories[cls] if 0 <= cls < len(self.categories) else f"class_{cls}"
                boxes.append(GtBox(category=name, box=Box(x=float(b["left"]), y=float(b["top"]),
                                                          w=float(b["width"]), h=float(b["height"]))))
        return AuairFrame(
            session=session, segment=segment, frame_index=index, seq=seq, time=t,
            image_name=item["image_name"],
            image_width=int(round(float(item.get("image_width:", item.get("image_width", 1920))))),
            image_height=int(round(float(item.get("image_height", 1080)))),
            telemetry=telemetry, gt_boxes=boxes)

    def iter_frames(self, session: str, start_index: int | None = None, end_index: int | None = None,
                    with_annotations: bool = True, pitch_deg: float | None = None) -> Iterator[AuairFrame]:
        """Frames of one session in time order.

        start_index / end_index are positions in that time order (`seq`, starting
        at 0; end is exclusive). They are not the numbers in the file names,
        because those repeat in sessions with an "xx" segment.
        with_annotations=False hides the labelled boxes (Stage B: the detector
        must find objects on its own).
        """
        items = self._index().get(session)
        if items is None:
            raise KeyError(f"session {session} not found; available: {', '.join(self.sessions())}")
        if pitch_deg is None:
            pitch_deg = float(self.settings["auair"]["default_pitch_deg"])
        lo = 0 if start_index is None else max(0, start_index)
        hi = len(items) if end_index is None else min(len(items), end_index)
        for seq in range(lo, hi):
            yield self._to_frame(items[seq], seq, with_annotations, pitch_deg)

    # -- images ----------------------------------------------------------------
    def read_image_bytes(self, image_name: str) -> bytes:
        if self.images_path.is_dir():
            return (self.images_path / image_name).read_bytes()
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.images_path)
        return self._zip.read(f"images/{image_name}")

    def read_image(self, image_name: str) -> np.ndarray:
        """The frame as a BGR uint8 array (OpenCV layout). May be smaller than
        the annotated size (the test fixture stores 640 px wide copies)."""
        import cv2                      # local-only dependency (requirements-local.txt)
        buf = np.frombuffer(self.read_image_bytes(image_name), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"could not decode {image_name}")
        return img

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None


@lru_cache(maxsize=1)
def default_dataset() -> AuairDataset:
    """The real dataset in data/auair/ (paths from settings.yaml)."""
    return AuairDataset()


def iter_frames(session: str, start_index: int | None = None, end_index: int | None = None,
                with_annotations: bool = True) -> Iterator[AuairFrame]:
    """Shortcut: frames of a session from the real dataset in data/auair/."""
    return default_dataset().iter_frames(session, start_index, end_index, with_annotations)
