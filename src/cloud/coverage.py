"""Coverage: which patch of ground the camera was watching, and when (no zones).

For every frame the camera's view is projected onto the ground (a polygon in
metres from the flight start point, see camera.camera_footprint). Consecutive
frames are merged into one interval while the drone barely moves, turns or
climbs (settings: coverage.merge_*), and the interval stores the union of
their footprints. A gap between frames longer than coverage.max_row_gap_s
ends the interval: AU-AIR has real gaps (missing frames), and nothing was
watched during them.

This lets answers be honest about blind spots: "was the spot 30 m north of the
start point being watched at 09:14?" -> CoverageIndex.was_watched(x, y, t).
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache

from shapely import wkt as shapely_wkt
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from src.cloud.camera import CameraModel, DroneState, camera_footprint
from src.cloud.georef import drone_state_from
from src.models import CoverageInterval, TelemetryRow


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


@dataclass
class _Open:
    start_t: datetime
    last_t: datetime
    pose: DroneState                      # pose at the start of the interval
    state: str
    polys: list[Polygon] = field(default_factory=list)


class CoverageBuilder:
    """Turns telemetry rows (one per frame) into merged coverage intervals."""

    def __init__(self, settings: dict, origin: dict, cam: CameraModel | None = None):
        c = settings["coverage"]
        self.origin = origin
        self.cam = cam
        self.max_gap = float(c["max_row_gap_s"])
        self.max_move = float(c["merge_max_move_m"])
        self.max_turn = float(c["merge_max_turn_deg"])
        self.max_climb = float(c["merge_max_climb_m"])
        self.frame_s = float(c.get("frame_s", 0.2))     # one frame at ~5 fps
        self.intervals: list[CoverageInterval] = []
        self._open: _Open | None = None

    def add(self, row: TelemetryRow) -> None:
        pose = drone_state_from(row.lat, row.lon, row.altitude_m, row.heading_deg, row.pitch_deg, self.origin)
        op = self._open
        if op is not None:
            gap = (row.time - op.last_t).total_seconds()
            same = (gap <= self.max_gap and row.state == op.state
                    and math.hypot(pose.x - op.pose.x, pose.y - op.pose.y) <= self.max_move
                    and _angle_diff(pose.yaw, op.pose.yaw) <= self.max_turn
                    and abs(pose.altitude - op.pose.altitude) <= self.max_climb)
            if same:
                op.last_t = row.time
                op.polys.append(camera_footprint(pose, self.cam))
                return
            # A real gap: the interval ends one frame after its last frame.
            # Otherwise it ends where the next one starts (no hole in between).
            self._close(op.last_t + timedelta(seconds=self.frame_s) if gap > self.max_gap else row.time)
        self._open = _Open(row.time, row.time, pose, row.state, [camera_footprint(pose, self.cam)])

    def _close(self, end_t: datetime) -> None:
        op = self._open
        if op is None:
            return
        # Hovering frames give near-identical polygons: dedupe before the union.
        uniq = list({p.wkt: p for p in op.polys}.values())
        poly = unary_union(uniq) if len(uniq) > 1 else uniq[0]
        poly = poly.simplify(0.25)
        c = poly.centroid
        self.intervals.append(CoverageInterval(start_t=op.start_t, end_t=end_t,
                                               footprint_wkt=poly.wkt, centre_x_m=round(c.x, 2),
                                               centre_y_m=round(c.y, 2), state=op.state))
        self._open = None

    def finish(self) -> list[CoverageInterval]:
        if self._open is not None:
            self._close(self._open.last_t + timedelta(seconds=self.frame_s))
        return self.intervals


def build_coverage(rows: list[TelemetryRow], settings: dict, origin: dict,
                   cam: CameraModel | None = None) -> list[CoverageInterval]:
    b = CoverageBuilder(settings, origin, cam)
    for r in sorted(rows, key=lambda r: r.time):
        b.add(r)
    return b.finish()


@lru_cache(maxsize=4096)
def _poly(text: str):
    return shapely_wkt.loads(text)


class CoverageIndex:
    """Time-ordered coverage intervals with fast queries."""

    def __init__(self, intervals: list[CoverageInterval] | None = None):
        self.intervals = sorted(intervals or [], key=lambda iv: iv.start_t)
        self._starts = [iv.start_t for iv in self.intervals]

    def at(self, t: datetime) -> CoverageInterval | None:
        """The interval the camera was in at time t (None during a gap)."""
        i = bisect.bisect_right(self._starts, t) - 1
        if i >= 0 and self.intervals[i].start_t <= t <= self.intervals[i].end_t:
            return self.intervals[i]
        return None

    def was_watched(self, x: float, y: float, t: datetime) -> bool:
        """Was the ground point (x, y) inside the camera view at time t?"""
        iv = self.at(t)
        return bool(iv and iv.footprint_wkt and _poly(iv.footprint_wkt).covers(Point(x, y)))

    def gaps(self, start: datetime | None = None, end: datetime | None = None,
             min_s: float = 0.0) -> list[tuple[datetime, datetime]]:
        """Stretches with no camera frames at all (between intervals), at least min_s long."""
        out = []
        for a, b in zip(self.intervals, self.intervals[1:]):
            g0, g1 = a.end_t, b.start_t
            if (g1 - g0).total_seconds() <= min_s:
                continue
            if (start and g1 < start) or (end and g0 > end):
                continue
            out.append((g0, g1))
        return out

    def watched_seconds(self, x: float, y: float, start: datetime, end: datetime) -> float:
        """How many seconds of [start, end] the point (x, y) was in view."""
        total = 0.0
        i = max(0, bisect.bisect_right(self._starts, start) - 1)
        for iv in self.intervals[i:]:
            if iv.start_t > end:
                break
            a, b = max(iv.start_t, start), min(iv.end_t, end)
            if b > a and iv.footprint_wkt and _poly(iv.footprint_wkt).covers(Point(x, y)):
                total += (b - a).total_seconds()
        return total
