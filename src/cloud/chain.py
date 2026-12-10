"""The cloud's reasoning chain in memory: upload rows -> positions -> IDs -> movement -> alerts.

    rows (from the edge)
      -> ground position of each object (camera maths, metres from the flight start point)
      -> object IDs (grouping by type + colour + plausible distance)
      -> sightings
      -> movement and events (motion.py)
      -> alerts (rules.py)

Nothing is stored here; src/cloud/pipeline.py writes the results to the run
database. Keeping the chain in one function means the scripts, the pipeline
and the tests all run exactly the same logic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from itertools import groupby
from typing import Iterable

from src.cloud.camera import CameraModel
from src.cloud.camera import pixel_to_ground
from src.cloud.georef import drone_state_from, gps_to_local, row_to_ground
from src.cloud.grouping import Grouper
from src.cloud.motion import MotionResult, all_events, analyse_all
from src.cloud.rules import RuleEngine
from src.models import Alert, Batch, EdgeAlarm, Event, Sighting, UploadRow


@dataclass
class ChainResult:
    sightings: list[Sighting] = field(default_factory=list)
    motion: dict[str, MotionResult] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)
    frame_times: list[datetime] = field(default_factory=list)
    edge_alarms: list[EdgeAlarm] = field(default_factory=list)
    rows: int = 0
    rows_off_ground: int = 0              # box above the horizon: no ground position
    rows_too_far: int = 0                 # placed farther than grouping.max_object_range_m from the drone
    rows_cut_off: int = 0                 # box cut off by the bottom of the frame: ground contact not visible
    rows_implausible: int = 0             # box far too wide on the ground for its type (bad label / detection)
    row_object: dict[str, str] = field(default_factory=dict)   # row_id -> object_id (for thumbnails)
    grouping_stats: dict = field(default_factory=dict)


def ground_width(row: UploadRow, origin: dict, cam: CameraModel | None) -> float | None:
    """Width on the ground (m) of a box's bottom edge: a quick size sanity check."""
    if row.box is None:
        return None
    d = drone_state_from(row.drone_lat, row.drone_lon, row.altitude_m, row.heading_deg, row.pitch_deg, origin)
    y = row.box.y + row.box.h
    a = pixel_to_ground(row.box.x, y, d, cam)
    b = pixel_to_ground(row.box.x + row.box.w, y, d, cam)
    return None if a is None or b is None else math.dist(a, b)


def run_chain(batches: Iterable[Batch], settings: dict, origin: dict,
              cam: CameraModel | None = None) -> ChainResult:
    out = ChainResult()
    rows: list[UploadRow] = []
    for b in batches:
        rows.extend(b.rows)
        out.frame_times.extend(tr.time for tr in b.telemetry)
        out.edge_alarms.extend(b.alarms)
    out.frame_times.sort()
    out.rows = len(rows)
    rows.sort(key=lambda r: (r.time, r.row_id))
    grouper = Grouper(settings)
    max_range = float(settings["grouping"]["max_object_range_m"])
    margin = float(settings["grouping"]["edge_margin_px"])
    max_width = {k: float(v) for k, v in settings["grouping"]["max_ground_width_m"].items()}
    frame_h = float(cam.height if cam else settings["camera"]["height"])
    pending_rows: dict[tuple, str] = {}   # (time, x, y) -> row_id, until the row gets an object ID
    for t, frame_rows in groupby(rows, key=lambda r: r.time):
        frame_rows = list(frame_rows)
        dets, ids = [], []
        for r in frame_rows:
            if r.box is not None and r.box.y + r.box.h >= frame_h - margin:
                out.rows_cut_off += 1
                continue
            pos = row_to_ground(r, origin, cam)
            if pos is None:
                out.rows_off_ground += 1
                continue
            drone = gps_to_local(r.drone_lat, r.drone_lon, origin)
            if math.dist(pos, drone) > max_range:
                out.rows_too_far += 1
                continue
            width = ground_width(r, origin, cam)
            if width is not None and width > max_width.get(r.object_type, 30.0):
                out.rows_implausible += 1
                continue
            dets.append((r.object_type, r.colour, pos[0], pos[1]))
            ids.append(r.row_id)
        sightings = grouper.process_frame(t, dets)
        out.sightings.extend(sightings)
        for (_, _, x, y), rid in zip(dets, ids):
            pending_rows[(t, x, y)] = rid
        for s_ in sightings:
            rid = pending_rows.pop((s_.t, s_.x_m, s_.y_m), None)
            if rid is not None:
                out.row_object[rid] = s_.object_id
    # Round positions to the millimetre exactly as the database stores them, so
    # events recomputed later from the database are identical to these.
    out.sightings = [Sighting(object_id=s_.object_id, t=s_.t, x_m=round(s_.x_m, 3), y_m=round(s_.y_m, 3))
                     for s_ in out.sightings]
    out.sightings.sort(key=lambda s: (s.t, s.object_id))
    out.grouping_stats = dict(grouper.stats)
    data_end = out.frame_times[-1] if out.frame_times else None
    out.motion = analyse_all(out.sightings, settings, data_end)
    out.events = all_events(out.motion)
    out.alerts = RuleEngine(settings).run(out.motion, out.frame_times, out.edge_alarms)
    return out
