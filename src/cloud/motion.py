"""Movement of each object, described without zones (BUILD_SPEC_V2 Section 4.4).

There is no property map. Everything is measured from one fixed, real point:
the FLIGHT START POINT (the GPS position of the session's first frame; it
stands in for where a docked drone would be based). Sightings are already in
metres from it (+x east, +y north), so the distance to it is simply
sqrt(x^2 + y^2).

For each object, its sightings are read in time order and:

1. Split into VIEWING STRETCHES. A gap of max_obs_gap_s or more without a
   sighting ends a stretch (the object left the camera view, or the camera
   looked elsewhere).
2. SMOOTHED with a short moving median (smooth_window_s), so one wobbly box
   cannot create a fake movement.
3. Given SPEED (m/s) and DIRECTION (compass bearing of travel, shown as one of
   8 directions such as NE) from the smoothed positions over speed_window_s.
   No direction is given when it is slower than moving_min_speed_mps.
4. Marked MOVING or STOPPED: stopped when it stays within stop_radius_m (plus
   stop_radius_frac of its distance, because far positions are less precise)
   for at least stop_min_s.

Events (same thresholds everywhere, all in settings.yaml -> motion):

APPEARED     first sighting of a viewing stretch
LEFT_VIEW    last sighting before a gap of max_obs_gap_s or the end of the data
APPROACHING  distance to the start point falls by >= trend_min_m (+ trend_min_frac of
             the distance) over >= trend_min_s;
             reported ONCE when the trend starts, not every frame
MOVING_AWAY  the same with the distance growing
STOPPED      moving -> stopped; duration_s is filled when it moves again or
             leaves view for good
LOITER       a PERSON stopped for >= loiter_min_s

Observed vs inferred: when a stretch ends and the object is seen again later,
a change that happened while it was not seen is reported as INFERRED, with the
time window ("came closer between 09:14 and 09:15"), never with a made-up
time. A stop that continues at the same spot after a gap keeps going and is
marked inferred, because part of it was not watched.

This module only computes; it stores nothing. The same function is used by
the pipeline, the dashboard and the chatbot, so they always agree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Iterable, Sequence

from src.models import Event, Sighting

COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
COMPASS_WORDS = {"N": "north", "NE": "north-east", "E": "east", "SE": "south-east",
                 "S": "south", "SW": "south-west", "W": "west", "NW": "north-west"}


def bearing_deg(dx: float, dy: float) -> float:
    """Compass bearing of a movement dx east, dy north: 0 = north, 90 = east."""
    return math.degrees(math.atan2(dx, dy)) % 360.0


def compass(bearing: float) -> str:
    """0-360 degrees -> one of 8 directions (N, NE, E, ...)."""
    return COMPASS[int(((bearing % 360.0) + 22.5) // 45.0) % 8]


@dataclass
class MotionPoint:
    """One sighting with its movement description (calculated, not stored)."""
    t: datetime
    x_m: float                       # as stored
    y_m: float
    sx_m: float                      # smoothed
    sy_m: float
    distance_m: float                # smoothed distance to the flight start point
    speed_mps: float | None
    bearing_deg: float | None
    direction: str | None            # N, NE, ... (only while moving)
    moving: bool
    stretch: int                     # which viewing stretch (0, 1, 2, ...)

    @property
    def speed_kmh(self) -> float | None:
        return None if self.speed_mps is None else self.speed_mps * 3.6


@dataclass
class MotionResult:
    object_id: str
    points: list[MotionPoint] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)


@dataclass
class _Params:
    smooth: float
    speed_window: float
    min_speed: float
    stop_r: float
    stop_frac: float
    stop_min: float
    trend_m: float
    trend_frac: float
    trend_s: float
    max_gap: float
    loiter_min: float

    @classmethod
    def from_settings(cls, settings: dict) -> "_Params":
        m = settings["motion"]
        return cls(float(m["smooth_window_s"]), float(m["speed_window_s"]),
                   float(m["moving_min_speed_mps"]), float(m["stop_radius_m"]),
                   float(m.get("stop_radius_frac", 0.0)), float(m["stop_min_s"]),
                   float(m["trend_min_m"]), float(m.get("trend_min_frac", 0.0)),
                   float(m["trend_min_s"]), float(m["max_obs_gap_s"]), float(m["loiter_min_s"]))

    def stop_radius(self, distance_m: float) -> float:
        """How far a 'stopped' object may wander: wider when far away (less precise)."""
        return self.stop_r + self.stop_frac * distance_m

    def trend_threshold(self, distance_m: float) -> float:
        """How much the distance must change to count as approaching / moving away."""
        return self.trend_m + self.trend_frac * distance_m


def _secs(a: datetime, b: datetime) -> float:
    return (b - a).total_seconds()


def split_stretches(sightings: Sequence[Sighting], max_gap_s: float) -> list[list[Sighting]]:
    """Viewing stretches: a gap of max_gap_s or more between sightings starts a new one."""
    out: list[list[Sighting]] = []
    for s in sightings:
        if out and _secs(out[-1][-1].t, s.t) < max_gap_s:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def _median(vals: list[float]) -> float:
    v = sorted(vals)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def smooth(stretch: Sequence[Sighting], window_s: float) -> list[tuple[float, float]]:
    """Centred moving median of x and y over +-window_s/2 (within one stretch).

    Near the start and end of a stretch the window shrinks symmetrically, so
    the first and last positions are not pulled towards the middle (which
    would make a moving object look slower than it is).
    """
    out = []
    n = len(stretch)
    t0, t1 = stretch[0].t, stretch[-1].t
    for i, s in enumerate(stretch):
        half = min(window_s / 2.0, _secs(t0, s.t), _secs(s.t, t1))
        lo, hi = i, i
        while lo > 0 and _secs(stretch[lo - 1].t, s.t) <= half + 1e-9:
            lo -= 1
        while hi + 1 < n and _secs(s.t, stretch[hi + 1].t) <= half + 1e-9:
            hi += 1
        win = stretch[lo:hi + 1]
        out.append((_median([w.x_m for w in win]), _median([w.y_m for w in win])))
    return out


def _detail(distance=None, speed_mps=None, bearing=None, **extra) -> dict:
    d = {}
    if distance is not None:
        d["distance_m"] = round(distance, 1)
    if speed_mps is not None:
        d["speed_mps"] = round(speed_mps, 2)
        d["speed_kmh"] = round(speed_mps * 3.6)
    if bearing is not None:
        d["bearing_deg"] = round(bearing)
        d["direction"] = compass(bearing)
    d.update(extra)
    return d


def analyse(object_id: str, sightings: Iterable[Sighting], settings: dict,
            data_end: datetime | None = None, object_type: str | None = None) -> MotionResult:
    """Movement description and events for ONE object.

    `sightings` may come in any order; they are sorted by time. `data_end` is
    the time of the last frame of the run (decides when the system could know
    that the object left view at the end). `object_type` defaults to the first
    part of the object ID ('person-dark-1' -> 'person').
    """
    p = _Params.from_settings(settings)
    typ = object_type or object_id.split("-")[0]
    sights = sorted(sightings, key=lambda s: s.t)
    res = MotionResult(object_id)
    if not sights:
        return res
    stretches = split_stretches(sights, p.max_gap)

    def ev(kind, t, **kw) -> Event:
        e = Event(object_id=object_id, type=kind, time=t, **kw)
        res.events.append(e)
        return e

    # Trend state (APPROACHING / MOVING_AWAY), carried across stretches.
    trend: str | None = None
    hi = lo = None                    # (distance, time, x, y) running extremes since the last change
    # Stop state.
    stop: dict | None = None          # {"anchor": (x, y), "start": t, "last": t, "event": Event, "loiter": Event|None, "inferred": bool}
    prev_last: MotionPoint | None = None

    def close_stop(end_t: datetime, how: str) -> None:
        nonlocal stop
        if stop is None:
            return
        dur = int(round(_secs(stop["start"], end_t)))
        for e in (stop["event"], stop["loiter"]):
            if e is not None:
                e.duration_s = dur
                e.details["ended"] = how
                if stop["inferred"]:
                    e.inferred = True
                    e.window_start, e.window_end = stop["window"]
        stop = None

    for k, stretch in enumerate(stretches):
        sm = smooth(stretch, p.smooth)
        pts: list[MotionPoint] = []
        for s, (sx, sy) in zip(stretch, sm):
            pts.append(MotionPoint(s.t, s.x_m, s.y_m, sx, sy, math.hypot(sx, sy),
                                   None, None, None, True, k))
        # Speed and direction over speed_window_s.
        j = 0
        for i, pt in enumerate(pts):
            while j < i and _secs(pts[j].t, pt.t) > p.speed_window:
                j += 1
            dt = _secs(pts[j].t, pt.t)
            if dt >= min(0.5, p.speed_window / 2):
                dx, dy = pt.sx_m - pts[j].sx_m, pt.sy_m - pts[j].sy_m
                pt.speed_mps = math.hypot(dx, dy) / dt
                if pt.speed_mps >= p.min_speed:
                    pt.bearing_deg = bearing_deg(dx, dy)
                    pt.direction = compass(pt.bearing_deg)

        first = pts[0]
        # ---- what happened while it was out of view --------------------------------
        if prev_last is not None:
            gap_start, gap_end = prev_last.t, first.t
            if stop is not None and math.dist((first.sx_m, first.sy_m), stop["anchor"]) <= stop["radius"]:
                stop["inferred"] = True                    # still at the same spot: the stop goes on
                stop["window"] = (gap_start, gap_end)
            else:
                close_stop(gap_start, "left view")
            change = first.distance_m - prev_last.distance_m
            need = p.trend_threshold(min(first.distance_m, prev_last.distance_m))
            kind = None
            if change <= -need and trend != "APPROACHING":
                kind = "APPROACHING"
            elif change >= need and trend != "MOVING_AWAY":
                kind = "MOVING_AWAY"
            if kind and stop is None:
                ev(kind, gap_end, window_start=gap_start, window_end=gap_end, inferred=True,
                   detected_at=gap_end,
                   details=_detail(first.distance_m, from_distance_m=round(prev_last.distance_m, 1)))
                trend = kind
        hi = lo = (first.distance_m, first.t, first.sx_m, first.sy_m)

        # ---- APPEARED ------------------------------------------------------------------
        extra = {}
        if prev_last is not None:
            extra["out_of_view_s"] = int(round(_secs(prev_last.t, first.t)))
        ev("APPEARED", first.t, detected_at=first.t,
           details=_detail(first.distance_m, appearance=k + 1, **extra))

        # ---- walk through the stretch -------------------------------------------------
        a = 0                                               # earliest point within stop_r of the current one
        for i, pt in enumerate(pts):
            here = (pt.sx_m, pt.sy_m)
            # Stops.
            if stop is not None:
                if math.dist(here, stop["anchor"]) > stop["radius"]:
                    close_stop(pts[i - 1].t if i > 0 else pt.t, "moved")
                    a = i
                    hi = lo = (pt.distance_m, pt.t, pt.sx_m, pt.sy_m)
                else:
                    stop["last"] = pt.t
                    if (stop["loiter"] is None and typ == "person"
                            and _secs(stop["start"], pt.t) >= p.loiter_min):
                        stop["loiter"] = ev("LOITER", stop["start"],
                                            detected_at=stop["start"] + timedelta(seconds=p.loiter_min),
                                            details=_detail(math.hypot(*stop["anchor"]),
                                                            x_m=round(stop["anchor"][0], 1),
                                                            y_m=round(stop["anchor"][1], 1)))
            if stop is None:
                while a < i and math.dist(here, (pts[a].sx_m, pts[a].sy_m)) > p.stop_radius(pt.distance_m):
                    a += 1
                if _secs(pts[a].t, pt.t) >= p.stop_min:
                    run = pts[a:i + 1]                  # where it stood: median of the stop's points
                    anchor = (_median([q.sx_m for q in run]), _median([q.sy_m for q in run]))
                    e = ev("STOPPED", pts[a].t, detected_at=pt.t,
                           details=_detail(math.hypot(*anchor), x_m=round(anchor[0], 1),
                                           y_m=round(anchor[1], 1)))
                    stop = {"anchor": anchor, "radius": p.stop_radius(math.hypot(*anchor)),
                            "start": pts[a].t, "last": pt.t, "event": e, "loiter": None, "inferred": False}
                    trend = None                            # a new movement after the stop is reported again
                    if typ == "person" and _secs(pts[a].t, pt.t) >= p.loiter_min:
                        stop["loiter"] = ev("LOITER", pts[a].t,
                                            detected_at=pts[a].t + timedelta(seconds=p.loiter_min),
                                            details=_detail(math.hypot(*anchor)))
            if stop is not None:
                continue
            # Trends (only while not stopped).
            d = pt.distance_m
            if d > hi[0]:
                hi = (d, pt.t, pt.sx_m, pt.sy_m)
            if d < lo[0]:
                lo = (d, pt.t, pt.sx_m, pt.sy_m)
            for kind, ref, ok in (("APPROACHING", hi, hi[0] - d >= p.trend_threshold(d)),
                                  ("MOVING_AWAY", lo, d - lo[0] >= p.trend_threshold(lo[0]))):
                if trend != kind and ok and _secs(ref[1], pt.t) >= p.trend_s:
                    dt = _secs(ref[1], pt.t)
                    dx, dy = pt.sx_m - ref[2], pt.sy_m - ref[3]
                    speed = math.hypot(dx, dy) / dt if dt > 0 else None
                    ev(kind, ref[1], detected_at=pt.t,
                       details=_detail(d, speed, bearing_deg(dx, dy),
                                       from_distance_m=round(ref[0], 1)))
                    trend = kind
                    hi = lo = (d, pt.t, pt.sx_m, pt.sy_m)
                    break

        # ---- LEFT_VIEW -------------------------------------------------------------------
        last = pts[-1]
        is_final = k == len(stretches) - 1
        known_at = last.t + timedelta(seconds=p.max_gap)
        if is_final and data_end is not None:
            known_at = min(known_at, max(data_end, last.t))
        ev("LEFT_VIEW", last.t, detected_at=known_at, details=_detail(last.distance_m))
        res.points.extend(pts)
        prev_last = last

    if stop is not None:
        close_stop(stop["last"], "left view")

    # Mark the points that lie inside a stop as not moving.
    stops = [(e.time, e.time + timedelta(seconds=e.duration_s or 0)) for e in res.events if e.type == "STOPPED"]
    for pt in res.points:
        if any(a <= pt.t <= b for a, b in stops):
            pt.moving = False
            pt.direction = None
            pt.bearing_deg = None
    res.events.sort(key=lambda e: (e.time, _ORDER[e.type]))
    return res


_ORDER = {"APPEARED": 0, "APPROACHING": 1, "MOVING_AWAY": 1, "STOPPED": 2, "LOITER": 3, "LEFT_VIEW": 4}


def analyse_all(sightings: Iterable[Sighting], settings: dict,
                data_end: datetime | None = None) -> dict[str, MotionResult]:
    """analyse() for every object in a list of sightings, keyed by object ID."""
    by_obj: dict[str, list[Sighting]] = {}
    for s in sightings:
        by_obj.setdefault(s.object_id, []).append(s)
    return {oid: analyse(oid, ss, settings, data_end) for oid, ss in sorted(by_obj.items())}


def all_events(results: dict[str, MotionResult]) -> list[Event]:
    """Every event of every object, in time order."""
    evs = [e for r in results.values() for e in r.events]
    return sorted(evs, key=lambda e: (e.time, e.object_id, _ORDER[e.type]))
