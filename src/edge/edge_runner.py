"""Runs the edge module over a whole scenario.

For every frame it:
  1. reads the telemetry and turns it into a TelemetryRow
  2. runs the detector (structured or typed text)
  3. turns each detection into an UploadRow (colour finalised: low
     confidence -> "unknown")
  4. checks the offline backup rule (restricted zone at night)
  5. hands everything to the uploader, which sends it now or queues it

The edge does NO reasoning: no IDs, no zones in the upload, no events.
It yields upload batches, one per simulated second (or one big batch when
the link comes back after an outage).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

import psutil

from src.cloud.georef import local_to_gps
from src.config import DATA_DIR, get_settings
from src.edge.backup_rule import BackupRule
from src.edge.colour import finalise_colour
from src.edge.detector import detect
from src.edge.uploader import Uploader
from src.models import Batch, TelemetryRow, UploadRow


@dataclass
class EdgeStats:
    frames_processed: int = 0
    heartbeats: int = 0
    detections: int = 0
    rows_sent: int = 0
    rows_queued: int = 0
    max_queue_len: int = 0
    max_upload_delay_s: float = 0.0
    alarms: int = 0
    peak_rss_mb: float = 0.0


def _iter_frames(source: str | Path | Iterable[dict]) -> Iterator[dict]:
    if isinstance(source, (str, Path)):
        with open(source, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    else:
        yield from source


def _telemetry_row(frame: dict, settings: dict) -> TelemetryRow:
    t = datetime.fromisoformat(frame["time"])
    if "telemetry" in frame:
        tel = frame["telemetry"]
        return TelemetryRow(time=t, frame_no=frame.get("frame_no"), lat=tel["lat"], lon=tel["lon"],
                            altitude_m=tel["altitude_m"], heading_deg=tel["heading_deg"],
                            pitch_deg=tel["pitch_deg"], state=tel["state"],
                            location_label=tel.get("location_label"))
    # Typed text frame: no real pose. Put the drone over the stated location.
    info = frame.get("telemetry_text") or {}
    pos = info.get("position") or (0.0, 0.0)
    lat, lon = local_to_gps(*pos)
    zone = info.get("location_zone")
    return TelemetryRow(time=t, frame_no=frame.get("frame_no"), lat=lat, lon=lon,
                        altitude_m=float(settings["drone"]["altitude_m"]), heading_deg=0.0,
                        pitch_deg=float(settings["drone"]["pitch_deg"]), state="hovering",
                        location_label=zone, covered_zones_hint=[zone] if zone else [])


def run_edge(source: str | Path | Iterable[dict], settings: dict | None = None,
             outages: list[tuple[datetime, datetime]] | None = None,
             alarm_path: Path | None = None, stats: EdgeStats | None = None) -> Iterator[Batch]:
    """Process frames and yield the upload batches the cloud receives."""
    s = settings or get_settings()
    stats = stats if stats is not None else EdgeStats()
    uploader = Uploader(outages or [])
    backup = BackupRule(s, alarm_path if alarm_path is not None else DATA_DIR / "edge_alarms.jsonl")
    threshold = float(s["colour"]["confidence_threshold"])
    proc = psutil.Process()
    last_t = None

    for frame in _iter_frames(source):
        tel = _telemetry_row(frame, s)
        last_t = tel.time
        if frame.get("kind") == "heartbeat":
            stats.heartbeats += 1
            for batch in uploader.submit(tel.time, [], [tel], []):
                yield batch
            continue

        stats.frames_processed += 1
        rows, alarms = [], []
        for i, det in enumerate(detect(frame)):
            stats.detections += 1
            row = UploadRow(
                row_id=f"{tel.frame_no}-{i}", time=tel.time, frame_no=tel.frame_no or 0,
                object_type=det.type, colour=finalise_colour(det.colour, det.colour_confidence, threshold),
                confidence=det.confidence, drone_lat=tel.lat, drone_lon=tel.lon,
                altitude_m=tel.altitude_m, heading_deg=tel.heading_deg, pitch_deg=tel.pitch_deg,
                box=det.box, landmark_position=det.landmark_position)
            rows.append(row)
            alarm = backup.check(row)
            if alarm:
                alarms.append(alarm)
                stats.alarms += 1
        for batch in uploader.submit(tel.time, rows, [tel], alarms):
            stats.rows_sent += len(batch.rows)
            yield batch
        if stats.frames_processed % 2000 == 0:
            stats.peak_rss_mb = max(stats.peak_rss_mb, proc.memory_info().rss / 1e6)

    if last_t is not None:
        for batch in uploader.flush(last_t):
            stats.rows_sent += len(batch.rows)
            yield batch
    stats.rows_queued = uploader.rows_queued_total
    stats.max_queue_len = uploader.max_queue_len
    stats.max_upload_delay_s = uploader.max_delay_s
    stats.peak_rss_mb = max(stats.peak_rss_mb, proc.memory_info().rss / 1e6)
