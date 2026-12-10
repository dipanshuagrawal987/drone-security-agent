"""Grouping: gives every detection an object ID such as 'truck-blue-1'.

Identity = type + colour (spec decision). The number at the end separates
look-alike objects (same type and colour) that are clearly different: seen at
the same time in different places, or too far apart to be the same one.
Across separate visits the same type + colour re-uses its ID, so "the white
car came back" works. (Known limit: two identical vehicles visiting at
different times are merged.)

How a detection is matched, frame by frame (5 frames per second on AU-AIR):
 1. Continue a live track: same type, seen within `link_window_s`, and the
    distance is physically possible: its current speed (measured over about
    a second) plus what it could gain by accelerating at `max_accel_mps2`,
    capped at the type's top speed, plus an allowance for position noise
    (`distance_slack_m` + `distance_slack_frac` x its distance to the start
    point, because far positions are less precise). A parked car therefore cannot "jump" to a look-alike 40 m away
    when its own box goes missing for a moment (AU-AIR labels sometimes do).
    Colour must agree, but "unknown" counts as NO evidence, not as a colour:
    an "unknown" detection can continue a white car's track and vice versa.
    (On real footage about half of all colours are "unknown"; treating it as
    a colour of its own split one car into two half-seen objects.)
 2. Colour flip fix: a detection with a different KNOWN colour that sits
    right where a live track of the same type is expected is the same object
    with a colour error.
 3. Otherwise a new *pending* track starts. It must be seen `track_confirm_n`
    times before it is logged, so one-off noise never becomes an object.
 4. When a pending track is confirmed, its colour is the most common known
    colour among its first sightings ("unknown" only if none was known), and
    it gets an ID:
    a. it re-uses an existing ID of that type + colour if that object is not
       visible right now and either was out of view for at least
       `reuse_min_gap_s` (a new visit) or could have got here (re-acquired);
       the one last seen closest to here wins, lowest number on ties;
    b. otherwise the next free number (car-white-2), or '<type>-<colour>-1'.
"""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime

from src.models import Sighting


@dataclass
class Track:
    obj_type: str
    last_t: datetime
    last_pos: tuple[float, float]
    first_pos: tuple[float, float]
    colour: str = "unknown"           # fixed once the track is confirmed
    object_id: str | None = None      # None while pending
    vel: tuple[float, float] = (0.0, 0.0)
    still_anchor: tuple[float, float] = (0.0, 0.0)
    still_since: datetime | None = None
    buffer: list[tuple[datetime, float, float]] = field(default_factory=list)
    votes: Counter = field(default_factory=Counter)
    hits: int = 0
    hist: deque = field(default_factory=lambda: deque(maxlen=20))   # recent (time, position)

    @property
    def base(self) -> str:
        return f"{self.obj_type}-{self.colour}"

    def known_colour(self) -> str:
        """The track's colour so far: fixed if confirmed, else the leading known vote."""
        if self.object_id is not None:
            return self.colour
        known = [(n, c) for c, n in self.votes.items() if c != "unknown"]
        return max(known)[1] if known else "unknown"

    def predicted(self, t: datetime) -> tuple[float, float]:
        dt = min(3.0, (t - self.last_t).total_seconds())   # do not extrapolate far
        return (self.last_pos[0] + self.vel[0] * dt, self.last_pos[1] + self.vel[1] * dt)


def _compatible(a: str, b: str) -> bool:
    return a == b or a == "unknown" or b == "unknown"


class Grouper:
    def __init__(self, settings: dict, confirm_n: int | None = None):
        g = settings["grouping"]
        self.link_window = float(g["link_window_s"])
        self.max_speed = {k: float(v) for k, v in g["max_speed_mps"].items()}
        self.slack = float(g["distance_slack_m"])
        self.slack_frac = float(g.get("distance_slack_frac", 0.0))
        self.max_accel = float(g["max_accel_mps2"])
        self.vel_base = float(g["velocity_baseline_s"])
        self.reuse_gap = float(g["reuse_min_gap_s"])
        self.same_time = float(g["same_time_window_s"])
        self.parked_speed = float(g["parked_max_speed_mps"])
        self.parked_still_s = float(g["parked_still_s"])
        self.still_radius = float(g["parked_still_radius_m"])
        self.confirm_n = int(confirm_n if confirm_n is not None else g["track_confirm_n"])
        self.pending_timeout = float(g["pending_timeout_s"])
        self.fix_radius = float(g["colour_fix_radius_m"])
        self.fix_window = float(g["colour_fix_window_s"])
        self.tracks: dict[str, Track] = {}          # confirmed, by object_id
        self.pending: list[Track] = []
        self.ids_by_base: dict[str, list[str]] = {}
        self.last_known: dict[str, tuple[datetime, tuple[float, float]]] = {}
        self.stats = {"colour_fixed": 0, "unknown_joined": 0, "noise_dropped": 0, "new_ids": 0,
                      "ids_reused": 0}

    # -- helpers ---------------------------------------------------------------
    def _is_parked(self, tr: Track) -> bool:
        return (tr.obj_type != "person" and tr.still_since is not None
                and (tr.last_t - tr.still_since).total_seconds() >= self.parked_still_s)

    def _reach(self, tr: Track, dt: float) -> float:
        """How far the object could plausibly have moved in dt seconds."""
        top = self.parked_speed if self._is_parked(tr) else self.max_speed.get(tr.obj_type, 20.0)
        speed = math.hypot(*tr.vel)
        kinematic = speed * dt + 0.5 * self.max_accel * dt * dt
        return min(top * dt, kinematic) + self.slack + self.slack_frac * math.hypot(*tr.last_pos)

    def _update(self, tr: Track, t: datetime, pos: tuple[float, float], colour: str) -> None:
        dt = (t - tr.last_t).total_seconds()
        if dt > 3:
            tr.hist.clear()
        tr.hist.append((t, pos))
        # Velocity over a baseline of about velocity_baseline_s: one frame apart, box
        # noise of a metre would look like 5 m/s.
        old = next(((ht, hp) for ht, hp in tr.hist if (t - ht).total_seconds() <= self.vel_base), None)
        if old is not None and (t - old[0]).total_seconds() >= 0.5 * self.vel_base:
            span = (t - old[0]).total_seconds()
            tr.vel = ((pos[0] - old[1][0]) / span, (pos[1] - old[1][1]) / span)
        elif dt > 3:
            tr.vel = (0.0, 0.0)
        if tr.still_since is None or math.dist(pos, tr.still_anchor) > self.still_radius:
            tr.still_anchor, tr.still_since = pos, t
        tr.last_t, tr.last_pos = t, pos
        tr.votes[colour] += 1
        tr.hits += 1

    # -- main entry point ----------------------------------------------------------
    def process_frame(self, t: datetime,
                      dets: list[tuple[str, str, float, float]]) -> list[Sighting]:
        """dets = [(type, colour, x, y)] for ONE frame time. Returns sightings to store."""
        out: list[Sighting] = []
        alive = []
        for p in self.pending:
            if (t - p.last_t).total_seconds() > self.pending_timeout:
                self.stats["noise_dropped"] += len(p.buffer)
            else:
                alive.append(p)
        self.pending = alive

        live = [tr for tr in list(self.tracks.values()) + self.pending
                if 0 < (t - tr.last_t).total_seconds() <= self.link_window]

        # Candidate (detection, track) pairs with a cost; cheapest first.
        pairs = []
        for i, (typ, colour, x, y) in enumerate(dets):
            for tr in live:
                if tr.obj_type != typ:
                    continue
                dt = (t - tr.last_t).total_seconds()
                d_last = math.dist((x, y), tr.last_pos)
                d_pred = math.dist((x, y), tr.predicted(t))
                tc = tr.known_colour()
                if _compatible(colour, tc):
                    if d_last <= self._reach(tr, dt):
                        kind = "same" if colour == tc else "unknown"
                        pairs.append((d_pred + (0.5 if kind == "unknown" else 0.0), i, id(tr), tr, kind))
                elif dt <= self.fix_window and d_pred <= self.fix_radius:
                    pairs.append((d_pred + 2.0, i, id(tr), tr, "fixed"))   # small penalty
        pairs.sort(key=lambda p: (p[0], p[1]))
        used_det, used_tr, assigned = set(), set(), {}
        for cost, i, tid, tr, kind in pairs:
            if i in used_det or tid in used_tr:
                continue
            used_det.add(i)
            used_tr.add(tid)
            assigned[i] = (tr, kind)

        touched: list[Track] = []
        for i, (typ, colour, x, y) in enumerate(dets):
            if i in assigned:
                tr, kind = assigned[i]
                if kind == "fixed":
                    self.stats["colour_fixed"] += 1
                elif kind == "unknown":
                    self.stats["unknown_joined"] += 1
            else:
                tr = Track(obj_type=typ, last_t=t, last_pos=(x, y), first_pos=(x, y))
                self.pending.append(tr)
            self._update(tr, t, (x, y), colour)
            touched.append(tr)
            if tr.object_id is not None:
                out.append(Sighting(object_id=tr.object_id, t=t, x_m=x, y_m=y))
                self.last_known[tr.object_id] = (t, (x, y))
            else:
                tr.buffer.append((t, x, y))

        # Confirm pending tracks that now have enough sightings.
        ready = [tr for tr in touched if tr.object_id is None and len(tr.buffer) >= self.confirm_n]
        for tr in ready:
            tr.colour = tr.known_colour()
        for base in sorted({tr.base for tr in ready}):
            group = [tr for tr in ready if tr.base == base]
            for tr, oid in self._assign_ids(base, group, t):
                self._confirm(tr, oid)
                out.extend(Sighting(object_id=oid, t=bt, x_m=bx, y_m=by) for bt, bx, by in tr.buffer)
                tr.buffer = []
        out.sort(key=lambda s: (s.t, s.object_id))
        return out

    def _assign_ids(self, base: str, group: list[Track], t: datetime) -> list[tuple[Track, str]]:
        existing = self.ids_by_base.get(base, [])
        busy = set()
        for oid in existing:
            tr = self.tracks.get(oid)
            if tr is None:
                continue
            age = (t - tr.last_t).total_seconds()
            if age <= self.same_time:
                busy.add(oid)               # identical-looking object visible right now
            elif age < self.reuse_gap and all(
                    math.dist(p.first_pos, tr.last_pos) > self._reach(tr, age) for p in group):
                busy.add(oid)               # recently seen somewhere it could not have come from
        available = [oid for oid in existing if oid not in busy]
        pairs = []
        for gi, tr in enumerate(group):
            for oid in available:
                _, pos = self.last_known.get(oid, (None, tr.first_pos))
                pairs.append((math.dist(tr.first_pos, pos), int(oid.rsplit("-", 1)[1]), gi, oid))
        pairs.sort()
        result, used_g, used_id = [], set(), set()
        for _, _, gi, oid in pairs:
            if gi in used_g or oid in used_id:
                continue
            used_g.add(gi)
            used_id.add(oid)
            self.stats["ids_reused"] += 1
            result.append((group[gi], oid))
        for gi, tr in enumerate(group):
            if gi not in used_g:
                n = len(self.ids_by_base.get(base, [])) + 1
                oid = f"{base}-{n}"
                self.ids_by_base.setdefault(base, []).append(oid)
                self.stats["new_ids"] += 1
                result.append((tr, oid))
        return result

    def _confirm(self, tr: Track, oid: str) -> None:
        old = self.tracks.get(oid)
        # Same ID re-appearing at the same spot (a parked car seen again later)
        # keeps its "stationary since" time.
        if old is not None and old.still_since is not None and \
                math.dist(old.still_anchor, tr.last_pos) <= self.still_radius:
            tr.still_anchor, tr.still_since = old.still_anchor, old.still_since
        tr.object_id = oid
        self.tracks[oid] = tr
        self.last_known[oid] = (tr.last_t, tr.last_pos)
        if tr in self.pending:
            self.pending.remove(tr)
