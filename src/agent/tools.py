"""Read-only tools the AI agents may call.

Each tool is a plain Python function over the cloud database. The AI never
touches the data directly: it asks for a tool, our code runs it, and the
small JSON result goes back to the model. Every list is capped (default 50
items) and every result carries `total_count`, so answers stay cheap and the
model knows when something was cut off.

Times can be given as "HH:MM", "HH:MM:SS" or full ISO timestamps. A bare
clock time is placed inside the night being analysed (so "00:30" means the
00:30 after the evening started, not the morning before).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable

from src.cloud.events import build_engine, derive_events
from src.cloud.formatting import display_name, event_line, split_object_id
from src.cloud.frame_index import get_frame_index, object_matches
from src.cloud.zones import zone_info, zone_label, zone_of
from src.config import get_property_map, parse_hhmm


class ToolError(ValueError):
    pass


class AgentTools:
    def __init__(self, db):
        self.db = db
        self.s = db.settings
        self.cap = int(self.s["agent"]["list_cap"])
        ds, de = db.get_meta("data_start"), db.get_meta("data_end")
        self.data_start = datetime.fromisoformat(ds) if ds else None
        self.data_end = datetime.fromisoformat(de) if de else None

    # -- argument helpers -------------------------------------------------------------
    def parse_time(self, value: Any, is_end: bool = False) -> datetime | None:
        if value in (None, ""):
            return None
        text = str(value).strip()
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            pass
        try:
            clock = parse_hhmm(text)
        except Exception as exc:
            raise ToolError(f"could not read time '{value}' (use HH:MM)") from exc
        base = self.data_start or datetime(2026, 12, 10, 12)
        t = datetime.combine(base.date(), clock)
        if t < base - timedelta(minutes=1):
            t += timedelta(days=1)             # e.g. 00:30 belongs to the same night
        if is_end and len(text) <= 5:
            t += timedelta(seconds=59)         # "until 00:10" includes 00:10:xx
        return t

    def _cap(self, items: list, key: str) -> dict:
        return {"total_count": len(items), "returned": min(len(items), self.cap),
                "truncated": len(items) > self.cap, key: items[: self.cap]}

    @staticmethod
    def _iso(t: datetime | None) -> str | None:
        return t.strftime("%Y-%m-%d %H:%M:%S") if t else None

    def _event_json(self, e) -> dict:
        return {"object_id": e.object_id, "name": display_name(e.object_id, self.s), "type": e.type,
                "zone": e.zone, "time": self._iso(e.time), "inferred": e.inferred,
                "window_start": self._iso(e.window_start), "window_end": self._iso(e.window_end),
                "duration_min": round(e.duration_s / 60, 1) if e.duration_s else None,
                "text": event_line(e, self.s)}

    @staticmethod
    def _recommendation(text: str | None) -> Any:
        if not text:
            return None
        try:
            return json.loads(text)
        except ValueError:
            return text

    # -- tools ------------------------------------------------------------------------
    def list_objects(self, object_type: str | None = None, colour: str | None = None,
                     start: str | None = None, end: str | None = None) -> dict:
        st, en = self.parse_time(start), self.parse_time(end, True)
        sightings = self.db.sightings(start=st, end=en)
        per: dict[str, list] = defaultdict(list)
        for s in sightings:
            per[s.object_id].append(s)
        events = derive_events(self.db)
        objs = []
        for oid, rows in sorted(per.items(), key=lambda kv: kv[1][0].t):
            typ, col, _ = split_object_id(oid)
            if object_type and not object_matches(oid, object_type):
                continue
            if colour and col != colour.lower():
                continue
            zones = Counter(zone_of(r.x_m, r.y_m) for r in rows)
            evs = [e for e in events if e.object_id == oid]
            objs.append({"object_id": oid, "name": display_name(oid, self.s), "type": typ,
                         "colour": col, "first_seen": self._iso(rows[0].t),
                         "last_seen": self._iso(rows[-1].t), "sightings": len(rows),
                         "zones_seen": [zone_label(z) for z, _ in zones.most_common()],
                         "in_events": sum(e.type == "IN" for e in evs),
                         "out_events": sum(e.type == "OUT" for e in evs)})
        return self._cap(objs, "objects")

    def _filtered_events(self, object_id=None, object_type=None, colour=None, event_type=None,
                         zone=None, start=None, end=None) -> list:
        evs = derive_events(self.db, object_id=object_id or None,
                            start=self.parse_time(start), end=self.parse_time(end, True),
                            colour=(colour or "").lower() or None,
                            event_type=event_type or None, zone=zone or None)
        if object_type:
            evs = [e for e in evs if object_matches(e.object_id, object_type)]
        return evs

    def get_events(self, object_id=None, object_type=None, colour=None, event_type=None,
                   zone=None, start=None, end=None) -> dict:
        evs = self._filtered_events(object_id, object_type, colour, event_type, zone, start, end)
        return self._cap([self._event_json(e) for e in evs], "events")

    def count_events(self, object_id=None, object_type=None, colour=None, event_type=None,
                     zone=None, start=None, end=None) -> dict:
        evs = self._filtered_events(object_id, object_type, colour, event_type, zone, start, end)
        by_obj = Counter(e.object_id for e in evs)
        return {"total_count": len(evs), "count": len(evs),
                "inferred_count": sum(e.inferred for e in evs),
                "by_object": [{"object_id": o, "name": display_name(o, self.s), "count": n}
                              for o, n in by_obj.most_common()]}

    def get_alerts(self, severity=None, start=None, end=None, rule_id=None) -> dict:
        sev = [x.strip().lower() for x in severity.split(",")] if isinstance(severity, str) and severity else severity
        alerts = self.db.alerts(severity=sev, start=self.parse_time(start), end=self.parse_time(end, True))
        if rule_id:
            alerts = [a for a in alerts if a.rule_id == rule_id.upper()]
        items = [{"id": a.id, "time": self._iso(a.t), "severity": a.severity, "rule_id": a.rule_id,
                  "object_id": a.object_id, "message": a.message, "reason": a.reason,
                  "source": a.source, "recommendation": self._recommendation(a.recommendation)}
                 for a in alerts]
        return self._cap(items, "alerts")

    def get_sightings(self, object_id: str, start=None, end=None) -> dict:
        if not object_id:
            raise ToolError("object_id is required")
        rows = self.db.sightings(object_id=object_id, start=self.parse_time(start),
                                 end=self.parse_time(end, True))
        step = max(1, len(rows) // self.cap + (1 if len(rows) % self.cap else 0))
        pts = [{"time": self._iso(r.t), "x_m": round(r.x_m, 1), "y_m": round(r.y_m, 1),
                "zone": zone_of(r.x_m, r.y_m)} for r in rows[::step]][: self.cap]
        return {"object_id": object_id, "total_count": len(rows), "returned": len(pts),
                "downsampled_every": step, "points": pts}

    def get_coverage(self, zone=None, start=None, end=None) -> dict:
        cov = build_engine(self.db).coverage
        st = self.parse_time(start) or self.data_start
        en = self.parse_time(end, True) or self.data_end
        if st is None or en is None:
            return {"total_count": 0, "note": "no data"}
        if zone:
            if zone not in zone_info():
                raise ToolError(f"unknown zone '{zone}'. Valid: {', '.join(zone_info())}")
            gaps = cov.coverage_gaps(zone, st, en)
            return {"zone": zone, "start": self._iso(st), "end": self._iso(en),
                    "watched_continuously": not gaps,
                    "percent_watched": cov.coverage_percent(zone, st, en),
                    "total_count": len(gaps),
                    "gaps": [{"start": self._iso(a), "end": self._iso(b),
                              "minutes": round((b - a).total_seconds() / 60, 1)}
                             for a, b in gaps][: self.cap]}
        per_zone = {z: cov.coverage_percent(z, st, en) for z in zone_info()}
        docked = [iv for iv in cov.intervals if iv.state == "docked" and iv.end_t >= st and iv.start_t <= en]
        return {"start": self._iso(st), "end": self._iso(en), "percent_watched_by_zone": per_zone,
                "total_count": len(docked),
                "docked_periods": [{"start": self._iso(iv.start_t), "end": self._iso(iv.end_t)}
                                   for iv in docked][: self.cap]}

    def frames(self, start=None, end=None, object_type=None) -> dict:
        fi = get_frame_index(self.db)
        st, en = self.parse_time(start), self.parse_time(end, True)
        if object_type:
            total = fi.count_by_object(object_type, st, en)
            recs = fi.frames_by_object(object_type, st, en, limit=self.cap)
        else:
            recs_all = fi.frames_by_time(st, en)
            total, recs = len(recs_all), recs_all[: self.cap]
        return {"total_count": total, "returned": len(recs), "truncated": total > len(recs),
                "frames": [{"frame_no": r.frame_no, "time": self._iso(r.time), "drone_zone": r.drone_zone,
                            "objects": [o["object_id"] for o in r.objects],
                            "description": r.description} for r in recs]}

    def describe_frame(self, time=None, frame_no=None) -> dict:
        fi = get_frame_index(self.db)
        if frame_no not in (None, ""):
            rec = fi.frame_at(frame_no=int(frame_no))
        else:
            rec = fi.frame_at(t=self.parse_time(time))
        if rec is None:
            return {"total_count": 0, "description": "No such frame."}
        return {"total_count": 1, "frame_no": rec.frame_no, "time": self._iso(rec.time),
                "description": rec.description}

    def property_zones(self) -> dict:
        pm = get_property_map()
        zones = [{"zone_id": z["zone_id"], "label": z["label"], "inside_property": z["inside"],
                  "meaning": z["meaning"], "watch_zone": z["zone_id"] in pm["watch_zones"],
                  "parking_zone": z["zone_id"] in pm["parking_zones"]} for z in pm["zones"]]
        return {"total_count": len(zones), "zones": zones}

    def scenario_overview(self) -> dict:
        events = derive_events(self.db)
        alerts = self.db.alerts()
        objs = self.db.object_ids()
        cov = build_engine(self.db).coverage
        gate_pct = (cov.coverage_percent("main_gate", self.data_start, self.data_end)
                    if self.data_start and self.data_end else None)
        sev_order = ["critical", "high", "medium", "low", "info"]
        return {"total_count": len(objs), "scenario": self.db.get_meta("scenario"),
                "start": self._iso(self.data_start), "end": self._iso(self.data_end),
                "objects": [{"object_id": o, "name": display_name(o, self.s)} for o in objs],
                "events_by_type": dict(Counter(e.type for e in events)),
                "inferred_events": sum(e.inferred for e in events),
                "alerts_by_severity": {s: n for s in sev_order
                                       if (n := sum(a.severity == s for a in alerts))},
                "main_gate_watched_percent": gate_pct,
                "max_upload_delay_s": self.db.get_meta("max_upload_delay_s")}


# ---------------------------------------------------------------------------
# Tool schemas (what the model is told about each tool)
# ---------------------------------------------------------------------------

_T = {"type": "string", "description": "Time as HH:MM (e.g. '23:55') or ISO timestamp"}
_FILTERS = {
    "object_id": {"type": "string", "description": "Exact object ID, e.g. 'truck-blue-1'"},
    "object_type": {"type": "string", "description": "car, truck, van, bike, bus or person"},
    "colour": {"type": "string", "description": "white, black, grey, red, blue, green, yellow, dark, light, unknown"},
    "event_type": {"type": "string", "enum": ["IN", "OUT", "PARKED", "LOITER"]},
    "zone": {"type": "string", "description": "Zone id, e.g. 'main_gate', 'driveway', 'restricted'"},
    "start": _T, "end": _T,
}


def _schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


TOOL_SPECS: list[dict] = [
    {"name": "list_objects", "description": "Objects seen (optionally filtered), with first/last seen times, zones and IN/OUT counts.",
     "parameters": _schema({k: _FILTERS[k] for k in ("object_type", "colour", "start", "end")})},
    {"name": "get_events", "description": "Derived IN/OUT/PARKED/LOITER events. Inferred events have a time window instead of an exact time.",
     "parameters": _schema(_FILTERS)},
    {"name": "count_events", "description": "Number of events matching the filters (e.g. how many times the blue truck came IN).",
     "parameters": _schema(_FILTERS)},
    {"name": "get_alerts", "description": "Alerts with severity, reason and the investigator's recommendation.",
     "parameters": _schema({"severity": {"type": "string", "description": "info, low, medium, high or critical (comma-separated allowed)"},
                            "rule_id": {"type": "string"}, "start": _T, "end": _T})},
    {"name": "get_sightings", "description": "Positions of one object over time (downsampled to at most 50 points).",
     "parameters": _schema({"object_id": _FILTERS["object_id"], "start": _T, "end": _T}, ["object_id"])},
    {"name": "get_coverage", "description": "What the drone was watching: for a zone, the unwatched gaps and percent watched; without a zone, percent per zone and docked periods.",
     "parameters": _schema({"zone": _FILTERS["zone"], "start": _T, "end": _T})},
    {"name": "frames", "description": "Frame index records (with text descriptions) by time range and/or object type.",
     "parameters": _schema({"start": _T, "end": _T, "object_type": {"type": "string", "description": "object type, colour or object ID"}})},
    {"name": "describe_frame", "description": "Text description of one frame, by time or frame number.",
     "parameters": _schema({"time": _T, "frame_no": {"type": "integer"}})},
    {"name": "property_zones", "description": "List of zones on the property map and what they mean.",
     "parameters": _schema({})},
    {"name": "scenario_overview", "description": "Time range, objects, event counts, alerts by severity and gate coverage for the whole night.",
     "parameters": _schema({})},
]


def run_tool(tools: AgentTools, name: str, args: dict | None) -> dict:
    """Execute one tool by name. Errors come back as data, never as a crash."""
    fn: Callable | None = getattr(tools, name, None) if name in {t["name"] for t in TOOL_SPECS} else None
    if fn is None:
        return {"error": f"unknown tool '{name}'", "total_count": 0}
    clean = {k: v for k, v in (args or {}).items() if v not in (None, "")}
    try:
        return fn(**clean)
    except (ToolError, TypeError, ValueError) as exc:
        return {"error": str(exc), "total_count": 0}


def summarise_result(result: dict) -> str:
    """One short line describing a tool result (shown in the agent trace)."""
    if "error" in result:
        return f"error: {result['error']}"
    for key in ("objects", "events", "alerts", "frames", "points", "gaps", "zones"):
        if key in result:
            return f"{result.get('total_count', len(result[key]))} {key}"
    if "count" in result:
        return f"count = {result['count']}"
    if "description" in result:
        return result["description"][:120]
    if "percent_watched_by_zone" in result:
        return "coverage by zone"
    return ", ".join(f"{k}={v}" for k, v in list(result.items())[:4])
