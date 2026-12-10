"""Scenario generator: the "ground truth" of one simulated night.

It decides, with a fixed random seed:
  * the drone patrol (waypoints, hover times, the planned recharge absence)
  * where every actor (car, truck, person...) is at every second
  * when the edge loses internet

Actors are timed so that their key moments (entering, leaving) happen while
the drone is actually looking at the gate - exactly like the story in the
spec - except actor A5, who arrives on purpose while the drone is recharging.

The ground truth is saved for the TESTS only. The pipeline never reads it:
the cloud must work everything out from simulated detections, like a real
system would.
"""
from __future__ import annotations

import bisect
import json
import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from src.cloud.zones import is_inside_property, zone_of
from src.config import anchor_time, get_property_map, get_settings, scenario_bounds

# Hover positions for each patrol waypoint: (x, y, heading). The heading points
# the camera at the waypoint's area (e.g. at the gate the drone looks south).
WAYPOINTS: dict[str, tuple[float, float, float]] = {
    "main_gate": (0.0, 28.0, 180.0),
    "driveway": (0.0, 12.0, 0.0),
    "parking": (-8.0, 35.0, 270.0),
    "back_yard": (-20.0, 55.0, 0.0),
    "restricted": (40.0, 55.0, 0.0),
}
PATROL_ORDER = ["main_gate", "driveway", "parking", "back_yard", "restricted"]


# ---------------------------------------------------------------------------
# Drone patrol
# ---------------------------------------------------------------------------

@dataclass
class PatrolSegment:
    start: datetime
    end: datetime
    kind: str                     # hover | fly | docked
    p0: tuple[float, float]
    p1: tuple[float, float]
    heading: float
    waypoint: str | None = None


@dataclass
class Patrol:
    segments: list[PatrolSegment]
    altitude: float
    pitch: float
    _starts: list[datetime] = field(default_factory=list)

    def __post_init__(self):
        self._starts = [s.start for s in self.segments]

    def segment_at(self, t: datetime) -> PatrolSegment | None:
        i = bisect.bisect_right(self._starts, t) - 1
        if i < 0:
            return None
        seg = self.segments[i]
        return seg if t <= seg.end else None

    def state_at(self, t: datetime) -> dict | None:
        """Drone x, y, heading and state ('hovering', 'flying', 'docked')."""
        seg = self.segment_at(t)
        if seg is None:
            return None
        span = (seg.end - seg.start).total_seconds() or 1.0
        f = min(1.0, max(0.0, (t - seg.start).total_seconds() / span))
        x = seg.p0[0] + f * (seg.p1[0] - seg.p0[0])
        y = seg.p0[1] + f * (seg.p1[1] - seg.p0[1])
        state = {"hover": "hovering", "fly": "flying", "docked": "docked"}[seg.kind]
        return {"x": x, "y": y, "heading": seg.heading, "state": state,
                "altitude": self.altitude, "pitch": self.pitch}

    def hover_windows(self, waypoint: str) -> list[tuple[datetime, datetime]]:
        return [(s.start, s.end) for s in self.segments
                if s.kind == "hover" and s.waypoint == waypoint]

    def nearest_window(self, waypoint: str, near: datetime) -> tuple[datetime, datetime]:
        """The hover window at `waypoint` whose start is closest to `near`."""
        return min(self.hover_windows(waypoint),
                   key=lambda w: abs((w[0] - near).total_seconds()))

    def next_window(self, waypoint: str, after: datetime) -> tuple[datetime, datetime]:
        for w in self.hover_windows(waypoint):
            if w[0] >= after:
                return w
        raise ValueError(f"No {waypoint} hover after {after}")


def _heading_to(p0, p1) -> float:
    return math.degrees(math.atan2(p1[0] - p0[0], p1[1] - p0[1])) % 360.0


def build_patrol(settings: dict, rng: random.Random) -> Patrol:
    d = settings["drone"]
    start, end = scenario_bounds(settings)
    recharge_after = anchor_time(settings["scenario"]["recharge"]["after"], settings)
    recharge_until = anchor_time(settings["scenario"]["recharge"]["until"], settings)
    dock = tuple(get_property_map()["dock"])
    speed = float(d["speed_mps"])

    segs: list[PatrolSegment] = []
    t, pos = start, dock

    def fly(to_xy):
        nonlocal t, pos
        dist = math.dist(pos, to_xy)
        if dist < 0.01:
            return
        dur = timedelta(seconds=dist / speed)
        segs.append(PatrolSegment(t, t + dur, "fly", pos, to_xy, _heading_to(pos, to_xy)))
        t, pos = t + dur, to_xy

    recharged = False
    idx = 0
    while t < end:
        name = PATROL_ORDER[idx % len(PATROL_ORDER)]
        wx, wy, wh = WAYPOINTS[name]
        fly((wx, wy))
        hover = timedelta(seconds=rng.randint(d["hover_min_s"], d["hover_max_s"]))
        segs.append(PatrolSegment(t, t + hover, "hover", pos, pos, wh, name))
        t += hover
        idx += 1
        if not recharged and t >= recharge_after:
            # Planned absence: back to the dock, recharge, then restart the loop at the gate.
            fly(dock)
            segs.append(PatrolSegment(t, recharge_until, "docked", dock, dock, 0.0, "dock"))
            t, recharged, idx = recharge_until, True, 0
    return Patrol(segs, float(d["altitude_m"]), float(d["pitch_deg"]))


# ---------------------------------------------------------------------------
# Actors
# ---------------------------------------------------------------------------

@dataclass
class Actor:
    actor_id: str
    type: str
    colour: str
    display_name: str
    story: str
    colour_conf: float = 0.9               # how clearly its colour can be seen
    segments: list[list[tuple[datetime, float, float]]] = field(default_factory=list)

    def position_at(self, t: datetime) -> tuple[float, float] | None:
        """Interpolated position, or None if the actor is not in the scene."""
        for keys in self.segments:
            if keys[0][0] <= t <= keys[-1][0]:
                for (t0, x0, y0), (t1, x1, y1) in zip(keys, keys[1:]):
                    if t0 <= t <= t1:
                        span = (t1 - t0).total_seconds()
                        f = 0.0 if span <= 0 else (t - t0).total_seconds() / span
                        return (x0 + f * (x1 - x0), y0 + f * (y1 - y0))
                return (keys[-1][1], keys[-1][2])
        return None


class PathBuilder:
    """Builds a timed path from straight legs at constant speed."""

    def __init__(self, t0: datetime, xy: tuple[float, float]):
        self.keys: list[tuple[datetime, float, float]] = [(t0, xy[0], xy[1])]

    @property
    def t(self) -> datetime:
        return self.keys[-1][0]

    @property
    def xy(self) -> tuple[float, float]:
        return (self.keys[-1][1], self.keys[-1][2])

    def go(self, xy, speed: float) -> "PathBuilder":
        dt = math.dist(self.xy, xy) / speed
        self.keys.append((self.t + timedelta(seconds=dt), xy[0], xy[1]))
        return self

    def wait_until(self, t: datetime, rng: random.Random | None = None,
                   jitter_m: float = 0.0) -> "PathBuilder":
        """Stay put until time t. People fidget a little (jitter)."""
        if jitter_m > 0 and rng is not None:
            home = self.xy
            while self.t + timedelta(seconds=25) < t:
                nxt = self.t + timedelta(seconds=20)
                self.keys.append((nxt, home[0] + rng.uniform(-jitter_m, jitter_m),
                                  home[1] + rng.uniform(-jitter_m, jitter_m)))
            self.keys.append((t, home[0], home[1]))
        else:
            self.keys.append((t, self.xy[0], self.xy[1]))
        return self


def arrive(points: list[tuple[float, float]], speeds: list[float], anchor_index: int,
           anchor_t: datetime) -> PathBuilder:
    """Path through `points` timed so that points[anchor_index] is reached at anchor_t."""
    offset = sum(math.dist(points[i], points[i + 1]) / speeds[i] for i in range(anchor_index))
    pb = PathBuilder(anchor_t - timedelta(seconds=offset), points[0])
    for p, s in zip(points[1:], speeds):
        pb.go(p, s)
    return pb


ROAD_V, YARD_V, WALK_V = 8.0, 3.0, 1.3


def build_actors(settings: dict, patrol: Patrol, rng: random.Random) -> list[Actor]:
    start, end = scenario_bounds(settings)
    at = lambda hhmm: anchor_time(hhmm, settings)  # noqa: E731
    gate = lambda after: patrol.next_window("main_gate", after)  # noqa: E731
    # Arrivals use the gate hover closest to the story time; departures use the
    # first gate hover after the earliest allowed leaving time.
    gate_near = lambda hhmm: patrol.nearest_window("main_gate", at(hhmm))  # noqa: E731
    sec = lambda s: timedelta(seconds=s)  # noqa: E731
    actors: list[Actor] = []

    # A1 - owner's white car: arrives ~18:40, parks in the parking area all night.
    w = gate_near("18:40")
    pb = arrive([(-60, -8), (-2, -8), (-2, 0), (-2, 10), (-10, 14), (-24, 15)],
                [ROAD_V, YARD_V, YARD_V, YARD_V, YARD_V], 2, w[0] + sec(25))
    pb.wait_until(end)
    actors.append(Actor("A1", "car", "white", "White car (owner)",
                        "Arrives ~18:40 and parks for the night", segments=[pb.keys]))

    # A2 - blue truck: two delivery visits, stopping at the garage each time.
    segs = []
    for arrive_after, leave_after in (("19:30", None), ("22:10", "22:25")):
        w = gate_near(arrive_after)
        pb = arrive([(60, -8), (2, -8), (2, 0), (2, 10), (10, 14), (24, 16)],
                    [ROAD_V, YARD_V, YARD_V, YARD_V, YARD_V], 2, w[0] + sec(25))
        stop_end_after = pb.t + sec(600)
        if leave_after:
            stop_end_after = max(stop_end_after, at(leave_after))
        w2 = gate(stop_end_after)
        pb.wait_until(w2[0] + sec(15))
        for p, v in (((10, 12), YARD_V), ((2, 8), YARD_V), ((2, 0), YARD_V),
                     ((2, -8), YARD_V), ((60, -8), ROAD_V)):
            pb.go(p, v)
        segs.append(pb.keys)
    actors.append(Actor("A2", "truck", "blue", "Blue Ford F150",
                        "Delivery truck: two visits, stops at the garage each time", segments=segs))

    # A3 - person in dark clothing loitering at the gate around midnight.
    w = gate_near("23:55")
    pb = arrive([(-60, -8), (-3, -8), (1, 0), (2, 4)], [WALK_V, WALK_V, WALK_V], 2,
                w[0] + sec(30))
    w2 = gate(at("00:08"))
    pb.wait_until(w2[0] + sec(20), rng, jitter_m=1.0)
    for p in ((1, 0), (-3, -8), (-60, -8)):
        pb.go(p, WALK_V)
    actors.append(Actor("A3", "person", "dark", "Person (dark clothing)",
                        "Stands at the main gate 23:55-00:09 (loitering)", colour_conf=0.92,
                        segments=[pb.keys]))

    # A4 - a second white car while A1 is parked (must get car-white-2).
    w = gate_near("20:15")
    pb = arrive([(60, -8), (4, -8), (4, 0), (4, 10), (4, 45)], [ROAD_V, YARD_V, YARD_V, YARD_V],
                2, w[0] + sec(25))
    w2 = gate(at("20:40"))
    pb.wait_until(w2[0] + sec(15))
    for p, v in (((4, 10), YARD_V), ((4, 0), YARD_V), ((4, -8), YARD_V), ((60, -8), ROAD_V)):
        pb.go(p, v)
    actors.append(Actor("A4", "car", "white", "White car (visitor)",
                        "Second white car 20:15-20:40 while A1 is parked", segments=[pb.keys]))

    # A5 - grey car arriving during the recharge absence (only seen afterwards).
    pb = arrive([(60, -8), (2, -8), (2, 0), (2, 10), (-2, 20)], [ROAD_V, YARD_V, YARD_V, YARD_V],
                2, at("01:10"))
    pb.wait_until(end)
    actors.append(Actor("A5", "car", "grey", "Grey car",
                        "Enters at 01:10 while the drone is recharging", segments=[pb.keys]))

    # A6 - person in light clothing climbing into the restricted area from the back.
    w = patrol.nearest_window("restricted", at("00:30"))
    pb = PathBuilder(w[0] + sec(10), (45, 108))
    pb.go((35, 85), 1.2)
    pb.wait_until(pb.t + sec(240), rng, jitter_m=1.0)
    pb.go((45, 108), 1.2)
    actors.append(Actor("A6", "person", "light", "Person (light clothing)",
                        "Enters the restricted area from the back fence ~00:30 for 4 min",
                        segments=[pb.keys]))

    # A7 - red car passing on the road, never enters.
    w = gate_near("21:00")
    pb = arrive([(-60, -8), (0, -8), (60, -8)], [10.0, 10.0], 1, w[0] + sec(30))
    actors.append(Actor("A7", "car", "red", "Red car (passing)",
                        "Drives past on the road at ~21:00, never enters", segments=[pb.keys]))

    # A8 - extra: dark van on the road at night, colour too unclear -> 'unknown'.
    w = gate_near("23:20")
    pb = arrive([(60, -10), (0, -10), (-60, -10)], [9.0, 9.0], 1, w[0] + sec(40))
    actors.append(Actor("A8", "van", "black", "Van (colour unclear)",
                        "Passes on the road at night; colour reported as unknown", colour_conf=0.75,
                        segments=[pb.keys]))
    return actors


def true_transitions(actor: Actor) -> list[dict]:
    """Ground-truth IN/OUT moments (sampled every second)."""
    out = []
    for keys in actor.segments:
        t, prev = keys[0][0], None
        while t <= keys[-1][0]:
            pos = actor.position_at(t)
            inside = is_inside_property(zone_of(*pos))
            if prev is not None and inside != prev:
                out.append({"type": "IN" if inside else "OUT", "time": t.isoformat(),
                            "zone": zone_of(*pos)})
            prev = inside
            t += timedelta(seconds=1)
    return out


@dataclass
class Scenario:
    name: str
    settings: dict
    patrol: Patrol
    actors: list[Actor]
    start: datetime
    end: datetime
    outage: tuple[datetime, datetime]


def generate(name: str | None = None, settings: dict | None = None) -> Scenario:
    s = settings or get_settings()
    name = name or s["scenario"]["name"]
    seed = int(s["scenario"]["seed"])
    patrol = build_patrol(s, random.Random(seed))
    actors = build_actors(s, patrol, random.Random(seed + 7))
    start, end = scenario_bounds(s)
    outage = (anchor_time(s["scenario"]["outage"]["start"], s),
              anchor_time(s["scenario"]["outage"]["end"], s))
    return Scenario(name, s, patrol, actors, start, end, outage)


def ground_truth_dict(sc: Scenario) -> dict:
    return {
        "scenario": sc.name,
        "start": sc.start.isoformat(), "end": sc.end.isoformat(),
        "seed": sc.settings["scenario"]["seed"],
        "outage": [sc.outage[0].isoformat(), sc.outage[1].isoformat()],
        "patrol": [{"start": p.start.isoformat(), "end": p.end.isoformat(), "kind": p.kind,
                    "waypoint": p.waypoint, "p0": p.p0, "p1": p.p1, "heading": p.heading}
                   for p in sc.patrol.segments],
        "actors": [{"actor_id": a.actor_id, "type": a.type, "colour": a.colour,
                    "display_name": a.display_name, "story": a.story,
                    "first_seen_possible": a.segments[0][0][0].isoformat(),
                    "transitions": true_transitions(a),
                    "path": [[(t.isoformat(), round(x, 2), round(y, 2)) for t, x, y in keys]
                             for keys in a.segments]}
                   for a in sc.actors],
    }


def save_ground_truth(sc: Scenario, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "ground_truth.json"
    path.write_text(json.dumps(ground_truth_dict(sc), indent=1), encoding="utf-8")
    return path
