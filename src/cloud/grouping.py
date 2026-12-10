"""Grouping: gives every detection an object ID such as 'truck-blue-1'.

Identity = type + colour (spec decision). The number at the end only
separates two identical-looking objects seen at the SAME time in different
places. Across separate visits the same type + colour re-uses its ID, so
"the blue truck came in twice today" works. (Known limit: two identical
vehicles visiting at different times are merged.)

How a detection is matched, frame by frame:
 1. Continue a live track: same type + colour, seen within `link_window_s`,
    and the distance is physically possible (max speed x time + slack).
    A parked vehicle can only pull away slowly, so it cannot "jump" to a
    detection of a look-alike car 30 m away.
 2. Colour flip fix: if a detection has a different (known) colour but sits
    right where a live track of the same type is expected, it is the same
    object with a one-frame colour error (the detector gets 3% wrong).
    'unknown' colours are never merged with known ones.
 3. Otherwise a new *pending* track starts. It must be seen `track_confirm_n`
    times before it is logged. One-off noise (a wrong colour at the start of
    a pass) therefore never becomes a fake object.
 4. When a pending track is confirmed it gets an ID:
    a. if an identical-looking object is visible elsewhere right now -> next
       free number (car-white-2);
    b. otherwise it re-uses an existing ID of that type + colour (the one
       last seen closest to here; lowest number on ties);
    c. if none exists yet -> '<type>-<colour>-1'.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

from src.models import Sighting


@dataclass
class Track:
    base: str                        # 'truck-blue'
    obj_type: str
    colour: str
    last_t: datetime
    last_pos: tuple[float, float]
    first_pos: tuple[float, float]
    object_id: str | None = None     # None while pending
    vel: tuple[float, float] = (0.0, 0.0)
    still_anchor: tuple[float, float] = (0.0, 0.0)
    still_since: datetime | None = None
    buffer: list[tuple[datetime, float, float]] = field(default_factory=list)
    hits: int = 0

    def predicted(self, t: datetime) -> tuple[float, float]:
        dt = min(3.0, (t - self.last_t).total_seconds())   # do not extrapolate far
        return (self.last_pos[0] + self.vel[0] * dt, self.last_pos[1] + self.vel[1] * dt)


class Grouper:
    def __init__(self, settings: dict, confirm_n: int | None = None):
        g = settings["grouping"]
        self.link_window = float(g["link_window_s"])
        self.max_speed = {k: float(v) for k, v in g["max_speed_mps"].items()}
        self.slack = float(g["distance_slack_m"])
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
        self.stats = {"colour_fixed": 0, "noise_dropped": 0, "new_ids": 0}

    # -- helpers ---------------------------------------------------------------
    def _is_parked(self, tr: Track) -> bool:
        return (tr.obj_type != "person" and tr.still_since is not None
                and (tr.last_t - tr.still_since).total_seconds() >= self.parked_still_s)

    def _reach(self, tr: Track, dt: float) -> float:
        speed = self.parked_speed if self._is_parked(tr) else self.max_speed.get(tr.obj_type, 20.0)
        return speed * dt + self.slack

    def _update(self, tr: Track, t: datetime, pos: tuple[float, float]) -> None:
        dt = (t - tr.last_t).total_seconds()
        if 0 < dt <= 3:
            tr.vel = ((pos[0] - tr.last_pos[0]) / dt, (pos[1] - tr.last_pos[1]) / dt)
        elif dt > 3:
            tr.vel = (0.0, 0.0)
        if tr.still_since is None or math.dist(pos, tr.still_anchor) > self.still_radius:
            tr.still_anchor, tr.still_since = pos, t
        tr.last_t, tr.last_pos = t, pos
        tr.hits += 1

    # -- main entry point ----------------------------------------------------------
    def process_frame(self, t: datetime,
                      dets: list[tuple[str, str, float, float]]) -> list[Sighting]:
        """dets = [(type, colour, x, y)] for ONE frame time. Returns sightings to store."""
        out: list[Sighting] = []
        # Drop pending tracks that were never confirmed (noise).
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
            base = f"{typ}-{colour}"
            for tr in live:
                dt = (t - tr.last_t).total_seconds()
                d_last = math.dist((x, y), tr.last_pos)
                d_pred = math.dist((x, y), tr.predicted(t))
                if tr.base == base:
                    if d_last <= self._reach(tr, dt):
                        pairs.append((d_pred, i, id(tr), tr, False))
                elif (tr.obj_type == typ and tr.object_id is not None and colour != "unknown"
                      and tr.colour != "unknown" and dt <= self.fix_window
                      and d_pred <= self.fix_radius):
                    pairs.append((d_pred + 2.0, i, id(tr), tr, True))   # small penalty
        pairs.sort(key=lambda p: (p[0], p[1]))
        used_det, used_tr, assigned = set(), set(), {}
        for cost, i, tid, tr, fixed in pairs:
            if i in used_det or tid in used_tr:
                continue
            used_det.add(i)
            used_tr.add(tid)
            assigned[i] = (tr, fixed)

        touched: list[Track] = []
        for i, (typ, colour, x, y) in enumerate(dets):
            if i in assigned:
                tr, fixed = assigned[i]
                if fixed:
                    self.stats["colour_fixed"] += 1
            else:
                tr = Track(base=f"{typ}-{colour}", obj_type=typ, colour=colour, last_t=t,
                           last_pos=(x, y), first_pos=(x, y))
                self.pending.append(tr)
            self._update(tr, t, (x, y))
            touched.append(tr)
            if tr.object_id is not None:
                out.append(Sighting(object_id=tr.object_id, t=t, x_m=x, y_m=y))
                self.last_known[tr.object_id] = (t, (x, y))
            else:
                tr.buffer.append((t, x, y))

        # Confirm pending tracks that now have enough sightings.
        ready = [tr for tr in touched if tr.object_id is None and len(tr.buffer) >= self.confirm_n]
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
            elif age <= self.link_window and all(
                    math.dist(p.last_pos, tr.last_pos) > self._reach(tr, age) for p in group):
                busy.add(oid)               # recently seen somewhere it could not have left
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
        # Same ID re-appearing at the same spot (e.g. a parked car on the next
        # drone pass) keeps its "stationary since" time.
        if old is not None and old.still_since is not None and \
                math.dist(old.still_anchor, tr.last_pos) <= self.still_radius:
            tr.still_anchor, tr.still_since = old.still_anchor, old.still_since
        tr.object_id = oid
        self.tracks[oid] = tr
        self.last_known[oid] = (tr.last_t, tr.last_pos)
        if tr in self.pending:
            self.pending.remove(tr)
