"""Frame index: look up processed frames by time or by object (no zones).

Not stored as a table. It is assembled on demand (src/cloud/derived.py) from:
  * the drone track (one row per processed frame: time, image, drone position)
  * the sightings table (which objects were seen in which frame, and where)
  * the movement events (is an object stopped, and for how long)
  * the thumbnails saved by scripts/run_auair.py

Typical questions it answers:
  * "Show frames between 09:12 and 09:15"     -> frames_by_time
  * "Show all frames with a truck"            -> frames_by_object("truck")
  * "Describe frame 1234"                     -> describe_frame(1234)

Positions are described relative to the flight start point, e.g.
"White car 42 m NE of the start point, stopped 1 min".
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict
from datetime import datetime, timedelta

from src.cloud.derived import get_derived
from src.cloud.formatting import display_name, duration_text
from src.cloud.motion import bearing_deg, compass
from src.models import FrameRecord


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
    if q in ("people", "persons", "pedestrian", "pedestrians"):
        return parts[0] == "person"
    if q in ("vehicle", "vehicles"):
        return parts[0] != "person"
    return object_id.startswith(q + "-") or object_id.startswith(singular + "-")


def where_text(x: float, y: float) -> str:
    """'42 m NE of the start point' (or 'at the start point' when within 1 m)."""
    d = math.hypot(x, y)
    if d < 1.0:
        return "at the start point"
    return f"{d:.0f} m {compass(bearing_deg(x, y))} of the start point"


class FrameIndex:
    def __init__(self, db):
        self.db = db
        self.settings = db.settings
        self.derived = get_derived(db)
        self.frames = self.derived.track
        if not self.frames:                      # no track file: fall back to sighting times
            from src.cloud.derived import TrackFrame
            times = sorted({s.t for s in db.sightings()})
            self.frames = [TrackFrame(i, t, "", None, None, None, None, None) for i, t in enumerate(times)]
        self._times = [f.time for f in self.frames]
        self._by_t: dict[datetime, list[tuple[str, float, float]]] = defaultdict(list)
        for s in db.sightings():
            self._by_t[s.t].append((s.object_id, s.x_m, s.y_m))
        self._stays = defaultdict(list)
        for ev in self.derived.events:
            if ev.type in ("STOPPED", "LOITER"):
                self._stays[ev.object_id].append(ev)

    # -- building records ---------------------------------------------------------
    def _stopped_s(self, object_id: str, t: datetime) -> float | None:
        """Seconds the object had been stopped at time t (None if it was not stopped)."""
        best = None
        for ev in self._stays.get(object_id, []):
            if ev.duration_s is None:
                end = ev.time + timedelta(days=1)
            else:
                end = ev.time + timedelta(seconds=ev.duration_s)
            if ev.time <= t <= end:
                s = (t - ev.time).total_seconds()
                best = s if best is None else max(best, s)
        return best

    def _record(self, f) -> FrameRecord:
        objs = []
        for oid, ox, oy in sorted(self._by_t.get(f.time, [])):
            entry = {"object_id": oid, "name": display_name(oid, self.settings), "x_m": ox, "y_m": oy,
                     "distance_m": round(math.hypot(ox, oy), 1)}
            stopped = self._stopped_s(oid, f.time)
            if stopped is not None:
                entry["stopped_s"] = round(stopped)
            objs.append(entry)
        thumb = self.derived.thumb_path(f.frame_no)
        return FrameRecord(frame_no=f.frame_no, time=f.time, image_name=f.image_name or None,
                           drone_state=f.state, drone_x_m=f.x_m, drone_y_m=f.y_m, altitude_m=f.altitude_m,
                           heading_deg=f.heading_deg, objects=objs, description=self._describe(f, objs),
                           thumbnail=str(thumb) if thumb else None)

    def _describe(self, f, objs) -> str:
        head = f"Frame {f.frame_no} ({f.time:%H:%M:%S})"
        if f.x_m is not None:
            head += (f": drone {f.state} at {f.altitude_m:.0f} m height, {where_text(f.x_m, f.y_m)}, "
                     f"heading {compass(f.heading_deg)}.")
        else:
            head += "."
        if objs:
            parts = []
            for o in objs:
                p = f"{o['name']} {where_text(o['x_m'], o['y_m'])}"
                if o.get("stopped_s") is not None and o["stopped_s"] >= 5:
                    p += f", stopped {duration_text(o['stopped_s'])}"
                parts.append(p)
            return f"{head} Seen: " + "; ".join(parts) + "."
        return f"{head} Seen: nothing."

    # -- queries -------------------------------------------------------------------
    def frames_by_time(self, start: datetime | None = None, end: datetime | None = None,
                       limit: int | None = None) -> list[FrameRecord]:
        i = bisect.bisect_left(self._times, start) if start else 0
        j = bisect.bisect_right(self._times, end) if end else len(self.frames)
        sel = self.frames[i:j]
        if limit:
            sel = sel[:limit]
        return [self._record(f) for f in sel]

    def _times_with(self, query, start, end) -> list[datetime]:
        return sorted(t for t, objs in self._by_t.items()
                      if any(object_matches(o[0], query) for o in objs)
                      and (start is None or t >= start) and (end is None or t <= end))

    def frames_by_object(self, query: str | None, start: datetime | None = None,
                         end: datetime | None = None, limit: int | None = None) -> list[FrameRecord]:
        times = self._times_with(query, start, end)
        if limit:
            times = times[:limit]
        out = []
        for t in times:
            k = bisect.bisect_left(self._times, t)
            if k < len(self.frames) and self.frames[k].time == t:
                out.append(self._record(self.frames[k]))
        return out

    def count_by_object(self, query: str | None, start=None, end=None) -> int:
        return len(self._times_with(query, start, end))

    def frame_at(self, frame_no: int | None = None, t: datetime | None = None) -> FrameRecord | None:
        if frame_no is not None:
            for f in self.frames:
                if f.frame_no == frame_no:
                    return self._record(f)
            return None
        if t is None or not self.frames:
            return None
        k = bisect.bisect_right(self._times, t) - 1      # latest frame at or before t
        return self._record(self.frames[max(0, k)])

    def nearest_frame(self, t: datetime) -> FrameRecord | None:
        """The processed frame closest in time to t (before or after)."""
        if not self.frames:
            return None
        k = bisect.bisect_left(self._times, t)
        cands = [self.frames[i] for i in (k - 1, k) if 0 <= i < len(self.frames)]
        return self._record(min(cands, key=lambda f: abs((f.time - t).total_seconds())))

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
