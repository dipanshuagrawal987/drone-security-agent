"""Frame index: look up processed frames by time or by object.

Not stored as a table. It is assembled on demand from:
  * the drone track (per-frame drone position/state, saved by the pipeline)
  * the sightings table (which objects were seen in which frame)
  * coverage + events (was the gate covered, how long has an object been still)

Typical questions it answers:
  * "Show frames between 23:55 and 00:05"            -> frames_by_time
  * "Show all frames with a truck"                   -> frames_by_object("truck")
  * "Describe frame 21605"                           -> describe_frame(21605)
"""
from __future__ import annotations

import bisect
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from src.cloud.events import build_engine
from src.cloud.zones import zone_label, zone_of
from src.config import ROOT
from src.models import FrameRecord

STATE_NAMES = {0: "hovering", 1: "flying", 2: "docked"}


def object_matches(object_id: str, query: str | None) -> bool:
    """Does object_id match a query such as 'truck', 'blue', 'truck-blue' or an exact ID?"""
    if not query:
        return True
    q = query.strip().lower().replace(" ", "-")
    if q == object_id:
        return True
    parts = object_id.split("-")
    singular = q[:-1] if q.endswith("s") and q[:-1] in ("car", "truck", "van", "bike", "bus") else q
    if singular in (parts[0], parts[1]) or q in (parts[0], parts[1]):
        return True
    if q in ("people", "persons"):
        return parts[0] == "person"
    if q in ("vehicle", "vehicles"):
        return parts[0] != "person"
    return object_id.startswith(q + "-") or object_id.startswith(singular + "-")


class FrameIndex:
    def __init__(self, db):
        self.db = db
        self.settings = db.settings
        self.engine = build_engine(db)
        self.frames = self._load_track()
        self._times = [f[1] for f in self.frames]
        self._by_t: dict[datetime, list[tuple[str, float, float]]] = defaultdict(list)
        for s in db.sightings():
            self._by_t[s.t].append((s.object_id, s.x_m, s.y_m))
        self._stays = defaultdict(list)
        for ev in self.engine.all_events():
            if ev.type in ("PARKED", "LOITER"):
                self._stays[ev.object_id].append(ev)

    def _load_track(self) -> list[tuple]:
        """[(frame_no, time, x, y, heading, state, zone)] for real frames only."""
        rel = self.db.get_meta("drone_track_path")
        rows = []
        if rel:
            p = Path(rel)
            p = p if p.is_absolute() else ROOT / p
            if p.exists():
                rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
        out = []
        for fno, t, x, y, hdg, st, zone in rows:
            if fno is None:            # docked heartbeat, not a video frame
                continue
            out.append((int(fno), datetime.fromisoformat(t), x, y, hdg, STATE_NAMES.get(st, "?"), zone))
        if not out:                     # no track file: fall back to sighting times
            for i, t in enumerate(sorted({s.t for s in self.db.sightings()})):
                out.append((i + 1, t, None, None, None, None, None))
        out.sort(key=lambda f: f[1])
        return out

    # -- building records ---------------------------------------------------------
    def _stationary_min(self, object_id: str, t: datetime) -> int | None:
        for ev in self._stays.get(object_id, []):
            end = ev.time + timedelta(seconds=ev.duration_s or 0)
            if ev.time <= t <= end and ev.detected_at and t >= ev.detected_at:
                return round((t - ev.time).total_seconds() / 60)
        return None

    def _record(self, f: tuple) -> FrameRecord:
        fno, t, x, y, hdg, state, zone = f
        objs = []
        for oid, ox, oy in sorted(self._by_t.get(t, [])):
            entry = {"object_id": oid, "zone": zone_of(ox, oy), "x_m": ox, "y_m": oy}
            mins = self._stationary_min(oid, t)
            if mins is not None:
                entry["stationary_min"] = mins
            objs.append(entry)
        return FrameRecord(frame_no=fno, time=t, drone_zone=zone, drone_state=state, objects=objs,
                           description=self._describe(fno, t, state, zone, objs))

    def _describe(self, fno, t, state, zone, objs) -> str:
        alt = self.settings["drone"]["altitude_m"]
        where = zone_label(zone) if zone else "unknown area"
        head = f"Frame {fno} ({t:%H:%M:%S}): drone {state or 'over'} over {where} at {alt:.0f} m."
        if objs:
            parts = []
            for o in objs:
                p = f"{o['object_id']} at {zone_label(o['zone'])}"
                if o.get("stationary_min") is not None:
                    p += f", stationary {o['stationary_min']} min"
                parts.append(p)
            seen = "Seen: " + "; ".join(parts) + "."
        else:
            seen = "Seen: nothing."
        gate = "Gate covered." if "main_gate" in self.engine.coverage.zones_at(t) else "Gate not covered."
        return f"{head} {seen} {gate}"

    # -- queries -------------------------------------------------------------------
    def frames_by_time(self, start: datetime | None = None, end: datetime | None = None,
                       limit: int | None = None) -> list[FrameRecord]:
        i = bisect.bisect_left(self._times, start) if start else 0
        j = bisect.bisect_right(self._times, end) if end else len(self.frames)
        sel = self.frames[i:j]
        if limit:
            sel = sel[:limit]
        return [self._record(f) for f in sel]

    def frames_by_object(self, query: str | None, start: datetime | None = None,
                         end: datetime | None = None, limit: int | None = None) -> list[FrameRecord]:
        times = sorted(t for t, objs in self._by_t.items()
                       if any(object_matches(o[0], query) for o in objs)
                       and (start is None or t >= start) and (end is None or t <= end))
        if limit:
            times = times[:limit]
        out = []
        for t in times:
            k = bisect.bisect_left(self._times, t)
            if k < len(self.frames) and self.frames[k][1] == t:
                out.append(self._record(self.frames[k]))
        return out

    def count_by_object(self, query: str | None, start=None, end=None) -> int:
        return sum(1 for t, objs in self._by_t.items()
                   if any(object_matches(o[0], query) for o in objs)
                   and (start is None or t >= start) and (end is None or t <= end))

    def frame_at(self, frame_no: int | None = None, t: datetime | None = None) -> FrameRecord | None:
        if frame_no is not None:
            for f in self.frames:
                if f[0] == frame_no:
                    return self._record(f)
            return None
        if t is None or not self.frames:
            return None
        k = bisect.bisect_right(self._times, t) - 1      # latest frame at or before t
        return self._record(self.frames[max(0, k)])

    def describe_frame(self, frame_no: int | None = None, t: datetime | None = None) -> str:
        rec = self.frame_at(frame_no, t)
        return rec.description if rec else "No such frame."


_CACHE: dict[tuple, FrameIndex] = {}


def get_frame_index(db) -> FrameIndex:
    key = (str(db.path), db.version, id(db))
    fi = _CACHE.get(key)
    if fi is None:
        _CACHE.clear()
        fi = _CACHE[key] = FrameIndex(db)
    return fi


# Module-level helpers with the spec's names --------------------------------------
def frames_by_time(db, start=None, end=None, limit=None):
    return get_frame_index(db).frames_by_time(start, end, limit)


def frames_by_object(db, query, start=None, end=None, limit=None):
    return get_frame_index(db).frames_by_object(query, start, end, limit)


def describe_frame(db, frame_no=None, t=None) -> str:
    return get_frame_index(db).describe_frame(frame_no, t)
