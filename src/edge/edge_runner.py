"""Runs the edge module over AU-AIR frames.

For every processed frame it:
  1. turns the frame's telemetry into a TelemetryRow (sent even when nothing is seen)
  2. runs the detector: ground-truth boxes (Stage A) or YOLO (Stage B)
  3. reads each box's colour from the real image (same method in both stages;
     "unknown" when unsure)
  4. optionally checks an offline backup rule (decided in Phase 2)
  5. hands everything to the uploader, which sends it now or queues it

The edge does NO reasoning: no object IDs, no ground positions in the upload,
no events. It only reports what it sensed, exactly like BUILD_SPEC 7.4.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Iterator, Optional, Protocol

import numpy as np
import psutil

from src.config import get_settings
from src.edge.auair_source import AuairDataset, AuairFrame
from src.edge.colour import colour_for_box, road_reference
from src.edge.uploader import Uploader
from src.models import Batch, Detection, EdgeAlarm, TelemetryRow, UploadRow


class Detector(Protocol):
    name: str
    needs_image: bool

    def detect(self, frame: AuairFrame, image: Optional[np.ndarray] = None) -> list[Detection]: ...


@dataclass
class EdgeStats:
    frames_seen: int = 0
    frames_processed: int = 0
    images_read: int = 0
    detections: int = 0
    rows_sent: int = 0
    rows_queued: int = 0
    max_queue_len: int = 0
    max_upload_delay_s: float = 0.0
    alarms: int = 0
    colour_unknown: int = 0
    no_white_balance: int = 0          # frames with no road-like reference (colour read as-is)
    by_type: Counter = field(default_factory=Counter)
    by_colour: Counter = field(default_factory=Counter)
    seconds: float = 0.0
    peak_rss_mb: float = 0.0

    @property
    def frames_per_s(self) -> float:
        return self.frames_processed / self.seconds if self.seconds else 0.0


def telemetry_row(frame: AuairFrame) -> TelemetryRow:
    t = frame.telemetry
    return TelemetryRow(time=frame.time, frame_no=frame.seq, lat=t.lat, lon=t.lon,
                        altitude_m=t.altitude_m, heading_deg=t.heading_deg, pitch_deg=t.pitch_deg,
                        state=t.state)


def run_edge(frames: Iterable[AuairFrame], detector: Detector, dataset: AuairDataset,
             settings: dict | None = None, outages: list[tuple[datetime, datetime]] | None = None,
             backup=None, stats: EdgeStats | None = None,
             frame_step: int | None = None) -> Iterator[Batch]:
    """Process frames and yield the upload batches the cloud receives.

    dataset is where the images are read from (only when a frame has
    detections, or when the detector itself needs the image).
    backup, if given, is an object with .check(row) -> EdgeAlarm | None.
    frame_step=N processes every Nth frame (default: settings edge.frame_step).
    """
    s = settings or get_settings()
    stats = stats if stats is not None else EdgeStats()
    step = max(1, int(frame_step or s["edge"]["frame_step"]))
    cs = s["edge"]["colour"]
    band, road_sat, road_share = (float(cs["road_band_frac"]), float(cs["road_max_saturation"]),
                                  float(cs["road_min_share"]))
    uploader = Uploader(outages or [])
    proc = psutil.Process()
    t_start = time.perf_counter()
    last_t = None

    batch_size = int(getattr(detector, "batch_size", 1)) if hasattr(detector, "detect_batch") else 1

    def detected(chunk):
        """(frame, image, detections) for a chunk of frames; one detector call when it batches."""
        images = []
        for f in chunk:
            if detector.needs_image:
                images.append(dataset.read_image(f.image_name))
                stats.images_read += 1
            else:
                images.append(None)
        if batch_size > 1:
            dets_list = detector.detect_batch(chunk, images)
        else:
            dets_list = [detector.detect(f, im) for f, im in zip(chunk, images)]
        return zip(chunk, images, dets_list)

    def chunks():
        chunk = []
        for i, f in enumerate(frames):
            stats.frames_seen += 1
            if i % step:
                continue
            chunk.append(f)
            if len(chunk) >= batch_size:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    for chunk in chunks():
        for frame, image, dets in detected(chunk):
            stats.frames_processed += 1
            tel = telemetry_row(frame)
            last_t = tel.time

            reference = None
            if dets and image is None:
                image = dataset.read_image(frame.image_name)
                stats.images_read += 1
            if image is not None:
                reference = road_reference(image, band, road_sat, road_share)
                stats.no_white_balance += reference is None

            rows: list[UploadRow] = []
            alarms: list[EdgeAlarm] = []
            for j, det in enumerate(dets):
                colour, colour_conf = colour_for_box(image, det.box, det.type, frame.image_width,
                                                     frame.image_height, reference, s)
                stats.detections += 1
                stats.by_type[det.type] += 1
                stats.by_colour[colour] += 1
                stats.colour_unknown += colour == "unknown"
                row = UploadRow(
                    row_id=f"{frame.session}-{frame.seq}-{j}", time=frame.time, frame_no=frame.seq,
                    object_type=det.type, colour=colour, confidence=det.confidence,
                    drone_lat=tel.lat, drone_lon=tel.lon, altitude_m=tel.altitude_m,
                    heading_deg=tel.heading_deg, pitch_deg=tel.pitch_deg, box=det.box)
                rows.append(row)
                if backup is not None:
                    alarm = backup.check(row)
                    if alarm:
                        alarms.append(alarm)
                        stats.alarms += 1

            for batch in uploader.submit(tel.time, rows, [tel], alarms):
                stats.rows_sent += len(batch.rows)
                yield batch
            if stats.frames_processed % 500 == 0:
                stats.peak_rss_mb = max(stats.peak_rss_mb, proc.memory_info().rss / 1e6)

    if last_t is not None:
        for batch in uploader.flush(last_t):
            stats.rows_sent += len(batch.rows)
            yield batch
    stats.rows_queued = uploader.rows_queued_total
    stats.max_queue_len = uploader.max_queue_len
    stats.max_upload_delay_s = uploader.max_delay_s
    stats.seconds = time.perf_counter() - t_start
    stats.peak_rss_mb = max(stats.peak_rss_mb, proc.memory_info().rss / 1e6)
