"""Coverage: what the drone was (and was NOT) watching, and when.

For each telemetry row the camera footprint is projected onto the ground
and intersected with the zone polygons. Consecutive rows with the same set
of zones and the same state are merged into one interval, which is what the
`coverage` table stores. Docked periods have no zones.

This lets every answer be honest about blind spots: "the gate was not
watched between 00:56 and 01:45", or "the car entered while unobserved".
"""
from __future__ import annotations

import bisect
from datetime import datetime, timedelta
from functools import lru_cache

from src.cloud.georef import drone_state_from
from src.cloud.zones import zone_polygons
from src.models import CoverageInterval, TelemetryRow
from src.cloud.camera import DroneState, camera_footprint

TOLERANCE_S = 1.5          # gaps smaller than this (frame jitter) do not count


@lru_cache(maxsize=8192)
def _zones_for_pose(pose: DroneState, min_m2: float, min_frac: float) -> tuple[str, ...]:
    fp = camera_footprint(pose)
    out = []
    for zid, poly in zone_polygons():
        need = min(min_m2, min_frac * poly.area)
        if fp.intersects(poly) and fp.intersection(poly).area >= need:
            out.append(zid)
    return tuple(out)


def zones_covered(row: TelemetryRow, settings: dict) -> list[str]:
    if row.state == "docked":
        return []
    if row.covered_zones_hint is not None:          # typed text input
        return list(row.covered_zones_hint)
    d = drone_state_from(row.lat, row.lon, row.altitude_m, row.heading_deg, row.pitch_deg)
    pose = DroneState(round(d.x, 1), round(d.y, 1), round(d.altitude, 1), round(d.yaw, 1),
                      round(d.pitch, 1))
    c = settings["coverage"]
    return list(_zones_for_pose(pose, float(c["min_zone_overlap_m2"]),
                                float(c["min_zone_overlap_frac"])))


class CoverageIndex:
    """Time-ordered coverage intervals with fast queries."""

    def __init__(self, intervals: list[CoverageInterval] | None = None):
        self.intervals: list[CoverageInterval] = []
        self._starts: list[datetime] = []
        for iv in intervals or []:
            self.append(iv)

    def append(self, iv: CoverageInterval) -> None:
        self.intervals.append(iv)
        self._starts.append(iv.start_t)

    def _zone_intervals(self, zone: str, start: datetime, end: datetime):
        i = max(0, bisect.bisect_right(self._starts, start) - 1)
        for iv in self.intervals[i:]:
            if iv.start_t > end:
                break
            if iv.end_t >= start and zone in iv.zones_covered:
                yield iv

    def coverage_gaps(self, zone: str, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
        """Uncovered stretches of [start, end] for a zone."""
        gaps, cursor = [], start
        for iv in self._zone_intervals(zone, start, end):
            if (iv.start_t - cursor).total_seconds() > TOLERANCE_S:
                gaps.append((cursor, min(iv.start_t, end)))
            cursor = max(cursor, iv.end_t)
            if cursor >= end:
                break
        if (end - cursor).total_seconds() > TOLERANCE_S:
            gaps.append((cursor, end))
        return gaps

    def was_covered(self, zone: str, start: datetime, end: datetime) -> bool:
        """True if the zone was continuously covered from start to end."""
        return not self.coverage_gaps(zone, start, end)

    def coverage_percent(self, zone: str, start: datetime, end: datetime) -> float:
        total = (end - start).total_seconds()
        if total <= 0:
            return 100.0 if self.was_covered(zone, start, end) else 0.0
        missing = sum((b - a).total_seconds() for a, b in self.coverage_gaps(zone, start, end))
        return round(100.0 * max(0.0, total - missing) / total, 1)

    def zones_at(self, t: datetime) -> list[str]:
        i = bisect.bisect_right(self._starts, t) - 1
        if i >= 0 and self.intervals[i].start_t <= t <= self.intervals[i].end_t:
            return list(self.intervals[i].zones_covered)
        return []


class CoverageBuilder:
    """Streams telemetry rows into merged coverage intervals."""

    def __init__(self, settings: dict):
        self.settings = settings
        self.max_gap = timedelta(seconds=float(settings["coverage"]["max_row_gap_s"]))
        self.frame = timedelta(seconds=1.0 / float(settings["scenario"]["sim_fps"]))
        self.index = CoverageIndex()
        self.closed: list[CoverageInterval] = []     # not yet written to the DB
        self._open: CoverageInterval | None = None
        self._last_t: datetime | None = None

    def add(self, row: TelemetryRow) -> list[str]:
        """Add one telemetry row; returns the zones it covers."""
        zones = zones_covered(row, self.settings)
        t = row.time
        op = self._open
        if op is not None:
            gap = t - self._last_t
            if gap > self.max_gap:                       # no telemetry for a while
                op.end_t = self._last_t + self.frame
                self._close()
                op = None
            elif sorted(op.zones_covered) == sorted(zones) and op.state == row.state:
                op.end_t = t + self.frame                # extend
                self._last_t = t
                return zones
            else:
                op.end_t = t
                self._close()
                op = None
        self._open = CoverageInterval(start_t=t, end_t=t + self.frame, zones_covered=zones,
                                      state=row.state)
        self.index.append(self._open)
        self._last_t = t
        return zones

    def _close(self) -> None:
        if self._open is not None:
            self.closed.append(self._open)
            self._open = None

    def take_closed(self) -> list[CoverageInterval]:
        out, self.closed = self.closed, []
        return out

    def finish(self) -> list[CoverageInterval]:
        self._close()
        return self.take_closed()
