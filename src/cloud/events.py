"""Events: IN, OUT, PARKED and LOITER, derived from sightings (never stored).

For each object, sightings are read in time order and its zone is worked
out from the map. Rules (all deterministic, all thresholds in settings):

* Hysteresis: a new zone only counts after `zone_confirm_n` consecutive
  sightings in it (or one sighting after a long gap). A detection wobbling
  across a border therefore cannot create fake IN/OUT events.
* IN  = confirmed zone changes from 'outside' to any inside zone.
  OUT = inside zone -> 'outside'.
* Observed vs inferred: if the drone saw the change happen (gap between the
  last old-zone sighting and the first new-zone sighting <= max_obs_gap_s)
  the event gets that exact time. Otherwise it is INFERRED and carries a time
  window ("entered between 00:55 and 01:45") instead of a made-up time.
* An object first seen already inside, when the gate was not watched just
  before, gets an inferred IN covering the unwatched stretch.
* PARKED: a vehicle stays within 3 m in a parking zone for >= 2 min.
* LOITER: stays within 5 m in a watch zone (gate, restricted) for >= 2 min
  (person) or 5 min (vehicle).

The same tracker runs live in the pipeline (to raise alerts as data arrives)
and on demand for queries, so both always agree.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from src.cloud.coverage import CoverageIndex
from src.cloud.formatting import display_name, log_line, object_type_of
from src.cloud.zones import is_inside_property, parking_zones, watch_zones, zone_label, zone_of
from src.models import Event, LogEntry, Sighting, VEHICLE_TYPES


@dataclass
class _Stay:
    kind: str                     # PARKED | LOITER
    zone: str
    anchor: tuple[float, float]
    start: datetime
    last: datetime
    event: Event | None = None


class EventTracker:
    """Streaming event detector for ONE object."""

    def __init__(self, object_id: str, settings: dict, coverage: CoverageIndex,
                 data_start: datetime | None):
        e = settings["events"]
        self.object_id = object_id
        self.obj_type = object_type_of(object_id)
        self.is_vehicle = self.obj_type in VEHICLE_TYPES
        self.confirm_n = int(e["zone_confirm_n"])
        self.max_gap = float(e["max_obs_gap_s"])
        self.parked_min = float(e["parked_min_s"])
        self.parked_r = float(e["parked_radius_m"])
        self.loiter_r = float(e["loiter_radius_m"])
        self.loiter_min = float(e["loiter_min_s"]["vehicle" if self.is_vehicle else "person"])
        self.stay_gap = float(e["stay_max_gap_s"])
        self.lookback = float(e["first_seen_lookback_s"])
        self.coverage = coverage
        self.data_start = data_start
        self.settings = settings
        self._watch, self._park = set(watch_zones()), set(parking_zones())

        self.confirmed_zone: str | None = None
        self.last: Sighting | None = None
        self.last_in_confirmed: Sighting | None = None
        self.first_after: Sighting | None = None      # first sighting after leaving confirmed zone
        self.cand_zone: str | None = None
        self.cand_count = 0
        self.stays: dict[str, _Stay | None] = {"PARKED": None, "LOITER": None}
        self.events: list[Event] = []
        self.logs: list[LogEntry] = []

    # -- helpers ---------------------------------------------------------------
    def _log(self, kind: str, t: datetime, zone: str, text: str, inferred: bool = False) -> None:
        typ, colour = self.object_id.split("-")[0], self.object_id.split("-")[1]
        self.logs.append(LogEntry(time=t, object_id=self.object_id, object_type=typ, colour=colour,
                                  kind=kind, zone=zone, inferred=inferred, text=text))

    def _emit(self, ev: Event) -> Event:
        from src.cloud.formatting import event_line
        self.events.append(ev)
        if ev.type in ("IN", "OUT"):
            self._log(ev.type, ev.time, ev.zone, event_line(ev, self.settings), ev.inferred)
        return ev

    def _first_inside(self, s: Sighting, zone: str) -> list[Event]:
        """Object first seen already inside: did it come in while the gate was unwatched?"""
        if self.data_start is None:
            return []
        t = s.t
        look_from = max(self.data_start, t - timedelta(seconds=self.lookback))
        if self.coverage.was_covered("main_gate", look_from, t):
            return []                     # gate watched all along: it was already here
        gaps = self.coverage.coverage_gaps("main_gate", self.data_start, t)
        if not gaps:
            return []
        g_start, _ = gaps[-1]
        if g_start <= self.data_start and (t - self.data_start).total_seconds() < self.lookback:
            return []                     # no history before it (e.g. typed input): nothing to infer
        return [self._emit(Event(object_id=self.object_id, type="IN", zone=zone, time=t,
                                 window_start=g_start, window_end=t, inferred=True,
                                 detected_at=t))]

    def _zone_change(self, old: str, new: str) -> list[Event]:
        a, b = self.last_in_confirmed, self.first_after
        if a is None or b is None:
            return []
        gap = (b.t - a.t).total_seconds()
        inferred = gap > self.max_gap
        typ = None
        if not is_inside_property(old) and is_inside_property(new):
            typ, zone = "IN", new
        elif is_inside_property(old) and not is_inside_property(new):
            typ, zone = "OUT", old
        if typ is None:
            return []
        return [self._emit(Event(
            object_id=self.object_id, type=typ, zone=zone, time=b.t,
            window_start=a.t if inferred else None, window_end=b.t if inferred else None,
            inferred=inferred, detected_at=self.last.t if self.last else b.t))]

    def _stays(self, s: Sighting, zone: str) -> list[Event]:
        out = []
        for kind, zones, radius, min_s in (
                ("PARKED", self._park, self.parked_r, self.parked_min),
                ("LOITER", self._watch, self.loiter_r, self.loiter_min)):
            if kind == "PARKED" and not self.is_vehicle:
                continue
            stay = self.stays[kind]
            pos = (s.x_m, s.y_m)
            if zone not in zones:
                self.stays[kind] = None
                continue
            if (stay is None or stay.zone != zone or math.dist(pos, stay.anchor) > radius
                    or (s.t - stay.last).total_seconds() > self.stay_gap):
                self.stays[kind] = _Stay(kind, zone, pos, s.t, s.t)
                continue
            stay.last = s.t
            dur = (s.t - stay.start).total_seconds()
            if stay.event is None and dur >= min_s:
                stay.event = Event(object_id=self.object_id, type=kind, zone=zone, time=stay.start,
                                   duration_s=int(dur), detected_at=s.t)
                out.append(self._emit(stay.event))
                mins = round(dur / 60)
                verb = "parked" if kind == "PARKED" else "loitering"
                name = display_name(self.object_id, self.settings)
                self._log(kind, stay.start, zone, f"{name} {verb} at "
                          f"{zone_label(zone)} since {stay.start:%H:%M} ({mins} min so far).")
            elif stay.event is not None:
                stay.event.duration_s = int(dur)     # keep the duration up to date
        return out

    # -- main entry point ----------------------------------------------------------
    def add(self, s: Sighting) -> list[Event]:
        zone = zone_of(s.x_m, s.y_m)
        new_events: list[Event] = []
        prev = self.last
        gap = (s.t - prev.t).total_seconds() if prev else None
        name = display_name(self.object_id, self.settings)

        if self.confirmed_zone is None:                          # very first sighting
            self.confirmed_zone, self.last_in_confirmed = zone, s
            self._log("SPOTTED", s.t, zone, log_line(name, zone, s.t))
            if is_inside_property(zone):
                new_events += self._first_inside(s, zone)
        elif zone == self.confirmed_zone:
            if gap is not None and gap > self.max_gap:
                self._log("SPOTTED", s.t, zone, log_line(name, zone, s.t))   # new visit
            self.last_in_confirmed, self.first_after = s, None
            self.cand_zone, self.cand_count = None, 0
        else:
            if self.first_after is None:
                self.first_after = s
            if gap is not None and gap > self.max_gap:
                confirm = True                                   # long gap: accept at once
            else:
                if zone == self.cand_zone:
                    self.cand_count += 1
                else:
                    self.cand_zone, self.cand_count = zone, 1
                confirm = self.cand_count >= self.confirm_n
            if confirm:
                old = self.confirmed_zone
                self.last = s
                new_events += self._zone_change(old, zone)
                self.confirmed_zone, self.last_in_confirmed, self.first_after = zone, s, None
                self.cand_zone, self.cand_count = None, 0
                self._log("SPOTTED", s.t, zone, log_line(name, zone, s.t))
        self.last = s
        new_events += self._stays(s, zone)
        return new_events


class EventEngine:
    """Event trackers for all objects, fed one sighting at a time."""

    def __init__(self, settings: dict, coverage: CoverageIndex, data_start: datetime | None):
        self.settings = settings
        self.coverage = coverage
        self.data_start = data_start
        self.trackers: dict[str, EventTracker] = {}

    def add(self, s: Sighting) -> list[Event]:
        tr = self.trackers.get(s.object_id)
        if tr is None:
            tr = self.trackers[s.object_id] = EventTracker(s.object_id, self.settings,
                                                           self.coverage, self.data_start)
        return tr.add(s)

    def all_events(self) -> list[Event]:
        evs = [e for tr in self.trackers.values() for e in tr.events]
        return sorted(evs, key=lambda e: (e.time, e.object_id))

    def all_logs(self) -> list[LogEntry]:
        logs = [entry for tr in self.trackers.values() for entry in tr.logs]
        return sorted(logs, key=lambda e: (e.time, e.object_id))


# ---------------------------------------------------------------------------
# On-demand derivation from the database (cached per database version)
# ---------------------------------------------------------------------------

_CACHE: dict[tuple, EventEngine] = {}


def _data_start(db) -> datetime | None:
    v = db.get_meta("data_start")
    return datetime.fromisoformat(v) if v else None


def build_engine(db) -> EventEngine:
    key = (str(db.path), db.version, id(db))
    eng = _CACHE.get(key)
    if eng is None:
        settings = db.settings
        eng = EventEngine(settings, CoverageIndex(db.coverage()), _data_start(db))
        for s in db.sightings():
            eng.add(s)
        _CACHE.clear()          # keep only the latest (memory stays small)
        _CACHE[key] = eng
    return eng


def derive_events(db, object_id: str | None = None, start: datetime | None = None,
                  end: datetime | None = None, object_type: str | None = None,
                  colour: str | None = None, event_type: str | None = None,
                  zone: str | None = None) -> list[Event]:
    """Events matching the filters, in time order."""
    out = []
    for e in build_engine(db).all_events():
        parts = e.object_id.split("-")
        if object_id and e.object_id != object_id:
            continue
        if object_type and parts[0] != object_type:
            continue
        if colour and parts[1] != colour:
            continue
        if event_type and e.type != event_type.upper():
            continue
        if zone and e.zone != zone:
            continue
        stay_end = e.time + timedelta(seconds=e.duration_s or 0)
        if start and stay_end < start and (e.window_end or e.time) < start:
            continue
        if end and (e.window_start or e.time) > end:
            continue
        out.append(e)
    return out


def derive_logs(db) -> list[LogEntry]:
    return build_engine(db).all_logs()


def coverage_index(db) -> CoverageIndex:
    return build_engine(db).coverage
