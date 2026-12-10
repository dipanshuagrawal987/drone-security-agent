"""Read-only tools the AI agents may call (BUILD_SPEC_V2 Section 7).

Each tool is a plain Python function over ONE run database (one AU-AIR session,
one stage: A = annotated boxes, B = YOLO detections). The AI never touches the
data directly: it asks for a tool, our code runs it, and a small JSON result goes
back to the model. Every list is capped (settings agent.list_cap, default 50) and
every result carries `total_count`, so answers stay cheap and the model knows when
something was cut off.

There are no zones or property boundaries: this is real footage of public roads,
and positions, distances and directions are relative to the FLIGHT START POINT
(the first frame's GPS position).

Times can be given as "HH:MM", "HH:MM:SS" or full ISO timestamps. A clock time is
placed on the flight's own date (the real recording date).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from src.cloud.derived import get_derived
from src.cloud.formatting import display_name, duration_text, event_line, split_object_id
from src.cloud.frame_index import get_frame_index, object_matches, where_text
from src.config import after_hours_text, parse_hhmm
from src.models import EVENT_TYPES, VEHICLE_TYPES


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
        self.derived = get_derived(db)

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
            clock = parse_hhmm(text) if text.count(":") == 1 else datetime.strptime(text, "%H:%M:%S").time()
        except Exception as exc:
            raise ToolError(f"could not read time '{value}' (use HH:MM)") from exc
        base = self.data_start or datetime(2019, 8, 29)
        t = datetime.combine(base.date(), clock)
        if is_end and text.count(":") == 1:
            t += timedelta(seconds=59.999)         # "until 09:15" includes 09:15:xx
        return t

    def _cap(self, items: list, key: str) -> dict:
        return {"total_count": len(items), "returned": min(len(items), self.cap),
                "truncated": len(items) > self.cap, key: items[: self.cap]}

    @staticmethod
    def _iso(t: datetime | None) -> str | None:
        return t.strftime("%Y-%m-%d %H:%M:%S") if t else None

    def _event_json(self, e) -> dict:
        d = e.details or {}
        return {"object_id": e.object_id, "name": display_name(e.object_id, self.s), "type": e.type,
                "time": self._iso(e.time), "inferred": e.inferred,
                "window_start": self._iso(e.window_start), "window_end": self._iso(e.window_end),
                "duration_s": e.duration_s,
                "distance_m": d.get("distance_m"), "direction": d.get("direction"), "speed_kmh": d.get("speed_kmh"),
                "text": event_line(e, self.s)}

    @staticmethod
    def _recommendation(text: str | None) -> Any:
        if not text:
            return None
        try:
            return json.loads(text)
        except ValueError:
            return text

    def _matches(self, oid: str, object_type=None, colour=None, object_id=None) -> bool:
        if object_id and oid != object_id:
            return False
        if object_type and not object_matches(oid, object_type):
            return False
        if colour and split_object_id(oid)[1] != str(colour).lower().replace("gray", "grey"):
            return False
        return True

    # -- tools ------------------------------------------------------------------------
    def flight_overview(self) -> dict:
        """The whole run at a glance."""
        events, alerts = self.derived.events, self.db.alerts()
        objs = self.db.object_ids()
        gaps = self.derived.coverage.gaps(min_s=float(self.s["rules"]["gap_alert_s"]))
        sev_order = ["critical", "high", "medium", "low", "info"]
        ref = self.db.get_meta("reference_point") or {}
        return {
            "total_count": len(objs),
            "session": self.db.get_meta("session"), "stage": self.db.get_meta("stage_label"),
            "data": "real AU-AIR drone footage of public roads; no zones or property boundaries",
            "start": self._iso(self.data_start), "end": self._iso(self.data_end),
            "reference_point": {"name": "flight start point", "lat": ref.get("lat"), "lon": ref.get("lon")},
            "frames_processed": len(self.derived.track),
            "objects_by_type": dict(Counter(split_object_id(o)[0] for o in objs)),
            "events_by_type": dict(Counter(e.type for e in events)),
            "inferred_events": sum(e.inferred for e in events),
            "alerts_by_severity": {s: n for s in sev_order if (n := sum(a.severity == s for a in alerts))},
            "alerts_by_rule": dict(Counter(a.rule_id for a in alerts)),
            "after_hours_window": after_hours_text(self.s),
            "footage_gaps_over_20s": [{"start": self._iso(a), "end": self._iso(b),
                                       "seconds": round((b - a).total_seconds())} for a, b in gaps],
        }

    def list_objects(self, object_type: str | None = None, colour: str | None = None,
                     start: str | None = None, end: str | None = None) -> dict:
        st, en = self.parse_time(start), self.parse_time(end, True)
        per: dict[str, list] = defaultdict(list)
        for s in self.db.sightings(start=st, end=en):
            if self._matches(s.object_id, object_type, colour):
                per[s.object_id].append(s)
        ev_by = defaultdict(list)
        for e in self.derived.events:
            ev_by[e.object_id].append(e)
        objs = []
        for oid, rows in sorted(per.items(), key=lambda kv: kv[1][0].t):
            typ, col, _ = split_object_id(oid)
            evs = ev_by[oid]
            dists = [math.hypot(r.x_m, r.y_m) for r in rows]
            stopped = sum(e.duration_s or 0 for e in evs if e.type == "STOPPED")
            objs.append({"object_id": oid, "name": display_name(oid, self.s), "type": typ, "colour": col,
                         "first_seen": self._iso(rows[0].t), "last_seen": self._iso(rows[-1].t),
                         "sightings": len(rows), "times_seen": sum(e.type == "APPEARED" for e in evs),
                         "closest_m": round(min(dists), 1), "farthest_m": round(max(dists), 1),
                         "seconds_stopped": stopped,
                         "events": dict(Counter(e.type for e in evs))})
        return self._cap(objs, "objects")

    def _filtered_events(self, object_id=None, object_type=None, colour=None, event_type=None,
                         start=None, end=None, order_by="time") -> list:
        st, en = self.parse_time(start), self.parse_time(end, True)
        if event_type and str(event_type).upper() not in EVENT_TYPES:
            raise ToolError(f"unknown event_type '{event_type}'. Valid: {', '.join(EVENT_TYPES)}")
        evs = [e for e in self.derived.events
               if self._matches(e.object_id, object_type, colour, object_id)
               and (not event_type or e.type == str(event_type).upper())
               and (st is None or e.time >= st) and (en is None or e.time <= en)]
        if order_by == "duration":
            evs.sort(key=lambda e: -(e.duration_s or 0))
        elif order_by == "distance":
            evs.sort(key=lambda e: (e.details or {}).get("distance_m") or 1e9)
        return evs

    def get_events(self, object_id=None, object_type=None, colour=None, event_type=None,
                   start=None, end=None, order_by="time") -> dict:
        evs = self._filtered_events(object_id, object_type, colour, event_type, start, end, order_by)
        return self._cap([self._event_json(e) for e in evs], "events")

    def count_events(self, object_id=None, object_type=None, colour=None, event_type=None,
                     start=None, end=None) -> dict:
        evs = self._filtered_events(object_id, object_type, colour, event_type, start, end)
        by_obj = Counter(e.object_id for e in evs)
        return {"total_count": len(evs), "count": len(evs),
                "inferred_count": sum(e.inferred for e in evs),
                "by_object": [{"object_id": o, "name": display_name(o, self.s), "count": n}
                              for o, n in by_obj.most_common()]}

    def get_alerts(self, severity=None, rule_id=None, start=None, end=None) -> dict:
        sev = ([x.strip().lower() for x in severity.split(",")] if isinstance(severity, str) and severity
               else severity)
        alerts = self.db.alerts(severity=sev, start=self.parse_time(start), end=self.parse_time(end, True))
        if rule_id:
            alerts = [a for a in alerts if a.rule_id == str(rule_id).upper()]
        items = [{"id": a.id, "time": self._iso(a.t), "severity": a.severity, "rule_id": a.rule_id,
                  "object_id": a.object_id, "message": a.message, "reason": a.reason,
                  "source": a.source, "recommendation": self._recommendation(a.recommendation)}
                 for a in alerts]
        out = self._cap(items, "alerts")
        out["by_rule"] = dict(Counter(a.rule_id for a in alerts))
        return out

    def get_track(self, object_id: str, start=None, end=None) -> dict:
        """Positions of one object with distance, speed and direction (smoothed)."""
        if not object_id:
            raise ToolError("object_id is required")
        res = self.derived.motion.get(object_id)
        if res is None:
            raise ToolError(f"no object '{object_id}'")
        st, en = self.parse_time(start), self.parse_time(end, True)
        pts = [p for p in res.points if (st is None or p.t >= st) and (en is None or p.t <= en)]
        step = max(1, math.ceil(len(pts) / self.cap)) if pts else 1
        out = [{"time": self._iso(p.t), "x_m": round(p.sx_m, 1), "y_m": round(p.sy_m, 1),
                "distance_m": round(p.distance_m, 1), "speed_kmh": p.speed_kmh, "direction": p.direction,
                "moving": p.moving} for p in pts[::step]][: self.cap]
        return {"object_id": object_id, "name": display_name(object_id, self.s), "total_count": len(pts),
                "returned": len(out), "downsampled_every": step, "points": out}

    def get_coverage(self, start=None, end=None, x_m=None, y_m=None) -> dict:
        """Gaps in the footage (nothing watched) and, for a ground spot, how long it was in view."""
        st = self.parse_time(start) or self.data_start
        en = self.parse_time(end, True) or self.data_end
        if st is None or en is None:
            return {"total_count": 0, "note": "no data"}
        cov = self.derived.coverage
        gaps = [(max(a, st), min(b, en)) for a, b in cov.gaps(st, en, min_s=1.0)]
        out = {"start": self._iso(st), "end": self._iso(en), "total_count": len(gaps),
               "seconds_without_footage": round(sum((b - a).total_seconds() for a, b in gaps)),
               "gaps": [{"start": self._iso(a), "end": self._iso(b), "seconds": round((b - a).total_seconds(), 1)}
                        for a, b in gaps][: self.cap]}
        if x_m not in (None, "") and y_m not in (None, ""):
            x, y = float(x_m), float(y_m)
            secs = cov.watched_seconds(x, y, st, en)
            out["spot"] = {"x_m": x, "y_m": y, "where": where_text(x, y), "seconds_in_view": round(secs, 1),
                           "percent_in_view": round(100 * secs / max(1e-9, (en - st).total_seconds()), 1)}
        return out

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
                "frames": [{"frame_no": r.frame_no, "time": self._iso(r.time),
                            "objects": [o["object_id"] for o in r.objects], "description": r.description,
                            "has_thumbnail": bool(r.thumbnail)} for r in recs]}

    def describe_frame(self, time=None, frame_no=None) -> dict:
        fi = get_frame_index(self.db)
        if frame_no not in (None, ""):
            rec = fi.frame_at(frame_no=int(frame_no))
        else:
            rec = fi.nearest_frame(self.parse_time(time)) if time else None
        if rec is None:
            return {"total_count": 0, "description": "No such frame."}
        return {"total_count": 1, "frame_no": rec.frame_no, "time": self._iso(rec.time),
                "description": rec.description}

    def get_object_descriptions(self, object_id=None, object_type=None) -> dict:
        """Gemini's short descriptions of detections, made on the laptop when the run was uploaded."""
        desc = self.db.get_meta("descriptions") or []
        if self.db.get_meta("source") != "upload":
            return {"total_count": 0, "note": "this run has no Gemini descriptions (only uploaded runs have them)"}
        items = [d for d in desc if self._matches(d["object_id"], object_type, None, object_id)]
        by_obj: dict[str, list] = defaultdict(list)
        for d in items:
            by_obj[d["object_id"]].append({"time": d.get("time", "")[11:19], "text": d["text"],
                                           "model": d.get("model")})
        objs = [{"object_id": o, "name": display_name(o, self.s), "descriptions": v} for o, v in by_obj.items()]
        out = self._cap(objs, "objects")
        out["pending"] = sum(d["text"] == "pending" for d in items)
        out["note"] = ("one line per detection, written by Gemini from the frame; 'pending' means Gemini's "
                       "quota ran out before it was asked")
        return out

    def compare_stages(self) -> dict:
        """Stage B (YOLO) vs Stage A (labelled boxes) for this session (BUILD_SPEC_V2 Section 5)."""
        path = Path(self.db.path).parent.parent / "comparison.json"
        if not path.exists():
            return {"total_count": 0, "note": "no comparison yet: run scripts/run_auair.py --compare"}
        r = json.loads(path.read_text(encoding="utf-8"))
        d = r["detector_accuracy"]
        m = r["downstream"]["object_matching"]

        def pr(x):
            return {"precision": x["precision"], "recall": x["recall"]}

        return {"total_count": 1, "session": r["session"], "detector": r["detector"]["weights"],
                "summary": r["interpretation"],
                "accuracy_iou50": pr(d["iou50"]["overall"]), "accuracy_centre_in_label": pr(d["centre"]["overall"]),
                "recall_by_type_centre": {t: v["recall"] for t, v in d["centre"]["by_type"].items() if v["labels"]},
                "recall_by_height_centre": {b: v["recall"] for b, v in d["centre"]["by_height"].items() if v["labels"]},
                "objects": r["downstream"]["objects"],
                "a_objects_found_split_missed": [m["found"], m["split"], m["missed"]],
                "alerts_by_rule": r["downstream"]["alerts_by_rule"]}


# ---------------------------------------------------------------------------
# Tool schemas (what the model is told about each tool)
# ---------------------------------------------------------------------------

_T = {"type": "string", "description": "Time as HH:MM or HH:MM:SS on the flight's date, or an ISO timestamp"}
_FILTERS = {
    "object_id": {"type": "string", "description": "Exact object ID, e.g. 'car-white-2' (type-colour-number)"},
    "object_type": {"type": "string", "description": "car, truck, van, bike, bus, person, or 'vehicle'"},
    "colour": {"type": "string", "description": "white, black, grey, red, blue, green, yellow, dark, light, unknown"},
    "event_type": {"type": "string", "enum": list(EVENT_TYPES)},
    "start": _T, "end": _T,
}


def _schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


TOOL_SPECS: list[dict] = [
    {"name": "flight_overview",
     "description": "The whole run: time span, frames, objects by type, events by type, alerts by severity and rule, "
                    "footage gaps, the demo after-hours window and the flight start point.",
     "parameters": _schema({})},
    {"name": "list_objects",
     "description": "Objects (IDs) seen, optionally filtered: first/last seen, times seen (visits), closest and "
                    "farthest distance from the flight start point, seconds stopped, event counts.",
     "parameters": _schema({k: _FILTERS[k] for k in ("object_type", "colour", "start", "end")})},
    {"name": "get_events",
     "description": "Movement events: APPEARED, LEFT_VIEW, APPROACHING (coming towards the flight start point), "
                    "MOVING_AWAY, STOPPED, LOITER (a person stopped >= 60 s). Each has a brief-style text line. "
                    "Inferred events (not observed directly) have a time window. order_by 'duration' puts the "
                    "longest stops first.",
     "parameters": _schema({**_FILTERS, "order_by": {"type": "string", "enum": ["time", "duration", "distance"]}})},
    {"name": "count_events", "description": "Number of events matching the filters, per object "
                                            "(e.g. how many times the white car appeared).",
     "parameters": _schema(_FILTERS)},
    {"name": "get_alerts", "description": "Alerts with severity, the reason (with numbers) and, for high/critical "
                                          "alerts, the investigator's recommendation.",
     "parameters": _schema({"severity": {"type": "string", "description": "info, low, medium, high or critical (comma-separated allowed)"},
                            "rule_id": {"type": "string"}, "start": _T, "end": _T})},
    {"name": "get_track", "description": "One object's path: position, distance to the flight start point, speed "
                                         "and compass direction over time (at most 50 points).",
     "parameters": _schema({"object_id": _FILTERS["object_id"], "start": _T, "end": _T}, ["object_id"])},
    {"name": "get_coverage", "description": "Gaps with no footage in a time range; with x_m/y_m (metres east/north "
                                            "of the start point) also how long that spot was in the camera view.",
     "parameters": _schema({"start": _T, "end": _T, "x_m": {"type": "number"}, "y_m": {"type": "number"}})},
    {"name": "frames", "description": "Processed frames (with a text description of what was seen) by time range "
                                      "and/or object type.",
     "parameters": _schema({"start": _T, "end": _T, "object_type": {"type": "string",
                                                                   "description": "object type, colour or object ID"}})},
    {"name": "describe_frame", "description": "Text description of the frame nearest a time, or by frame number.",
     "parameters": _schema({"time": _T, "frame_no": {"type": "integer"}})},
    {"name": "get_object_descriptions",
     "description": "Gemini's one-line descriptions of objects (type, colour, what it is doing), made from the "
                    "frames when an uploaded run was processed. Optional filter by object ID or type.",
     "parameters": _schema({"object_id": _FILTERS["object_id"], "object_type": _FILTERS["object_type"]})},
    {"name": "compare_stages", "description": "How accurate YOLO (Stage B) was compared with the dataset's labelled "
                                              "boxes (Stage A) for this session: precision, recall, by type and "
                                              "height, and the effect on objects and alerts.",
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
    for key in ("objects", "events", "alerts", "frames", "points"):
        if key in result:
            return f"{result.get('total_count', len(result[key]))} {key}"
    if "count" in result:
        return f"count = {result['count']}"
    if "gaps" in result:
        return f"{result['total_count']} footage gaps"
    if "description" in result:
        return result["description"][:120]
    if "summary" in result:
        return "stage comparison"
    if "pending" in result:
        return f"{result.get('total_count', 0)} described objects"
    if "events_by_type" in result:
        return "flight overview"
    return ", ".join(f"{k}={v}" for k, v in list(result.items())[:4])


__all__ = ["AgentTools", "TOOL_SPECS", "ToolError", "run_tool", "summarise_result", "VEHICLE_TYPES",
           "duration_text"]
