"""Frame source for "a folder of frames + a telemetry file" (BUILD_SPEC_V3 Section 4).

It plays the same role as AuairDataset for the edge (run_edge): it yields AuairFrame
objects in time order and reads their images. It only ever opens:
  * the JPEGs in the frames folder, and
  * the validated telemetry (src/edge/telemetry_csv.py).
It never opens AU-AIR annotations, so detections can only come from the detector
running on the images (YOLO).

Camera pitch per frame: the telemetry's camera_pitch_deg if given; otherwise, if the
file names are AU-AIR names (frame_<session>_...), that session's calibrated pitch from
config/auair_sessions.yaml; otherwise auair.default_pitch_deg from settings.yaml.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from src.config import get_auair_sessions, get_settings
from src.edge.auair_source import AuairFrame
from src.edge.telemetry_csv import TelemetryInput
from src.models import Telemetry


def session_from_names(names: list[str]) -> str | None:
    """The AU-AIR session if the file names look like frame_<session>_<segment>_<index>.jpg."""
    sessions = set()
    for n in names:
        parts = Path(n).stem.split("_")
        if len(parts) == 4 and parts[0] == "frame" and parts[1].isdigit() and len(parts[1]) == 14:
            sessions.add(parts[1])
        else:
            return None
    return sessions.pop() if len(sessions) == 1 else None


class FolderSource:
    def __init__(self, frames_dir: Path, telemetry: TelemetryInput, settings: dict | None = None):
        self.settings = settings or get_settings()
        self.frames_dir = Path(frames_dir)
        self.records = telemetry.records
        self.session = session_from_names([r.image_name for r in self.records])
        sc = get_auair_sessions().get(self.session, {}) if self.session else {}
        if sc.get("pitch_deg") is not None:
            self.default_pitch = float(sc["pitch_deg"])
            self.pitch_source = f"calibrated for AU-AIR session {self.session} (config/auair_sessions.yaml)"
        else:
            self.default_pitch = float(self.settings["auair"]["default_pitch_deg"])
            self.pitch_source = "settings default (auair.default_pitch_deg)"
        if all(r.camera_pitch_deg is not None for r in self.records):
            self.pitch_source = "telemetry file (camera_pitch_deg)"
        self.hfov_deg = float(sc.get("hfov_deg") or self.settings["camera"]["hfov_deg"])
        self._size: tuple[int, int] | None = None

    # -- images ---------------------------------------------------------------------
    def read_image_bytes(self, image_name: str) -> bytes:
        return (self.frames_dir / image_name).read_bytes()

    def read_image(self, image_name: str) -> np.ndarray:
        import cv2                      # local-only dependency (requirements-local.txt)
        img = cv2.imdecode(np.frombuffer(self.read_image_bytes(image_name), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"could not read the image {self.frames_dir / image_name}")
        return img

    def image_size(self) -> tuple[int, int]:
        """(width, height) of the frames, read once from the first image."""
        if self._size is None:
            img = self.read_image(self.records[0].image_name)
            self._size = (int(img.shape[1]), int(img.shape[0]))
        return self._size

    # -- frames ---------------------------------------------------------------------
    def pitch_of(self, i: int) -> float:
        p = self.records[i].camera_pitch_deg
        return self.default_pitch if p is None else float(p)

    def speeds(self) -> list[float]:
        """Horizontal drone speed (m/s) at each frame, from the neighbouring GPS positions."""
        from src.cloud.georef import gps_to_local
        o = {"lat": self.records[0].lat, "lon": self.records[0].lon}
        pts = [gps_to_local(r.lat, r.lon, o) for r in self.records]
        out = []
        for i in range(len(self.records)):
            a, b = max(0, i - 1), min(len(self.records) - 1, i + 1)
            dt = (self.records[b].time - self.records[a].time).total_seconds()
            out.append(0.0 if dt <= 0 else ((pts[b][0] - pts[a][0]) ** 2 + (pts[b][1] - pts[a][1]) ** 2) ** 0.5 / dt)
        return out

    def iter_frames(self, max_frames: int | None = None) -> Iterator[AuairFrame]:
        w, h = self.image_size()
        recs = self.records[:max_frames] if max_frames else self.records
        hover_max = float(self.settings["auair"]["hovering_max_speed_mps"])
        speeds = self.speeds()
        for seq, r in enumerate(recs):
            yield AuairFrame(
                session=self.session or "upload", segment="x", frame_index=seq, seq=seq, time=r.time,
                image_name=r.image_name, image_width=w, image_height=h,
                telemetry=Telemetry(time=r.time, lat=r.lat, lon=r.lon, altitude_m=r.altitude_m,
                                    heading_deg=r.heading_deg, pitch_deg=self.pitch_of(seq),
                                    speed_mps=speeds[seq],
                                    state="hovering" if speeds[seq] < hover_max else "flying"),
                gt_boxes=None)
