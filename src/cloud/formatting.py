"""All human-readable strings in one place, in the brief's style (BUILD_SPEC_V2 4.4).

Examples:
    "White car appeared, 09:14:05, 42 m from the start point."
    "White car coming towards the start point, heading NE at 28 km/h, 09:14:10."
    "Van stopped for 2 min 10 s, 09:18:00."
    "Person loitering, 09:21 (3 min, 18 m from the start point)."

There are no zones: places are described by their distance to the flight
start point (where the drone took off; a stand-in for a dock).
"""
from __future__ import annotations

from datetime import datetime

from src.config import get_settings
from src.models import Event

CLOTHING = {"dark": "dark clothing", "light": "light clothing"}
START = "the start point"
NOT_OBSERVED = "(not observed directly)"


def hhmm(t: datetime) -> str:
    return t.strftime("%H:%M")


def hhmmss(t: datetime) -> str:
    return t.strftime("%H:%M:%S")


def duration_text(seconds: float | int | None) -> str:
    """130 -> '2 min 10 s', 45 -> '45 s', 3600 -> '60 min'."""
    s = int(round(seconds or 0))
    if s < 60:
        return f"{s} s"
    m, r = divmod(s, 60)
    return f"{m} min {r} s" if r else f"{m} min"


def split_object_id(object_id: str) -> tuple[str, str, int]:
    """'truck-blue-1' -> ('truck', 'blue', 1)."""
    parts = object_id.split("-")
    if len(parts) >= 3 and parts[-1].isdigit():
        return parts[0], "-".join(parts[1:-1]), int(parts[-1])
    if len(parts) == 2:
        return parts[0], parts[1], 1
    return object_id, "unknown", 1


def object_type_of(object_id: str) -> str:
    return split_object_id(object_id)[0]


def display_name(object_id: str | None, settings: dict | None = None) -> str:
    """Friendly name: 'truck-blue-1' -> 'Blue truck' (or a configured override)."""
    if not object_id:
        return "Unknown object"
    s = settings if settings is not None else get_settings()
    override = (s.get("display_names") or {}).get(object_id)
    if override:
        return override
    typ, colour, n = split_object_id(object_id)
    if typ == "person":
        name = f"Person ({CLOTHING[colour]})" if colour in CLOTHING else "Person"
    elif colour == "unknown":
        name = f"{typ.capitalize()} (colour unknown)"
    else:
        name = f"{colour.capitalize()} {typ}"
    return f"{name} #{n}" if n > 1 else name


def _metres(d) -> str:
    return f"{round(d)} m"


def _heading(details: dict) -> str:
    """', heading NE at 28 km/h' (parts left out when unknown)."""
    out = ""
    if details.get("direction"):
        out += f", heading {details['direction']}"
    if details.get("speed_kmh") is not None:
        out += f" at {details['speed_kmh']} km/h" if out else f", at {details['speed_kmh']} km/h"
    return out


def _window(ev: Event) -> str:
    return f"between {hhmm(ev.window_start)} and {hhmm(ev.window_end)}"


def event_line(ev: Event, settings: dict | None = None) -> str:
    """One event as a log line in the brief's style."""
    name = display_name(ev.object_id, settings)
    d = ev.details or {}
    dist = d.get("distance_m")
    if ev.type == "APPEARED":
        where = f", {_metres(dist)} from {START}" if dist is not None else ""
        return f"{name} appeared, {hhmmss(ev.time)}{where}."
    if ev.type == "LEFT_VIEW":
        return f"{name} left the camera view, {hhmmss(ev.time)}."
    if ev.type in ("APPROACHING", "MOVING_AWAY"):
        if ev.inferred and ev.window_start and ev.window_end:
            verb = "came closer to" if ev.type == "APPROACHING" else "moved further from"
            change = ""
            if dist is not None and d.get("from_distance_m") is not None:
                change = f" ({_metres(d['from_distance_m'])} -> {_metres(dist)})"
            return f"{name} {verb} {START} {_window(ev)}{change} {NOT_OBSERVED}."
        verb = "coming towards" if ev.type == "APPROACHING" else "moving away from"
        return f"{name} {verb} {START}{_heading(d)}, {hhmmss(ev.time)}."
    if ev.type == "STOPPED":
        how_long = f" for {duration_text(ev.duration_s)}" if ev.duration_s is not None else ""
        tail = f" {NOT_OBSERVED}" if ev.inferred else ""
        return f"{name} stopped{how_long}, {hhmmss(ev.time)}{tail}."
    if ev.type == "LOITER":
        bits = []
        if ev.duration_s is not None:
            bits.append(duration_text(ev.duration_s))
        if dist is not None:
            bits.append(f"{_metres(dist)} from {START}")
        extra = f" ({', '.join(bits)})" if bits else ""
        tail = f" {NOT_OBSERVED}" if ev.inferred else ""
        return f"{name} loitering, {hhmm(ev.time)}{extra}{tail}."
    return f"{name}: {ev.type.lower()}, {hhmmss(ev.time)}."


def events_report(events: list[Event], settings: dict | None = None, newest_first: bool = False) -> list[str]:
    """One line per event in time order (answer to 'show all truck events')."""
    evs = sorted(events, key=lambda e: (e.time, e.object_id), reverse=newest_first)
    return [event_line(e, settings) for e in evs]


# -- alert messages (one function per rule) ------------------------------------

def msg_person_loiter(name: str, t: datetime, seconds: float, distance_m: float) -> str:
    return f"{name} loitering, {hhmm(t)} ({duration_text(seconds)}, {_metres(distance_m)} from {START})."


def msg_vehicle_stopped(name: str, t: datetime, seconds: float, distance_m: float) -> str:
    return f"{name} stopped for {duration_text(seconds)}, {_metres(distance_m)} from {START}, since {hhmm(t)}."


def msg_close_approach(name: str, t: datetime, distance_m: float, radius_m: float) -> str:
    return (f"{name} within {_metres(distance_m)} of the flight start point "
            f"(protected radius {_metres(radius_m)}), {hhmmss(t)}.")


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def msg_repeat_appearance(name: str, n: int, t: datetime) -> str:
    return f"{name} seen again, {_ordinal(n)} time today ({hhmm(t)})."


def msg_after_hours(name: str, t: datetime) -> str:
    return f"{name} appeared in the demo after-hours window, {hhmmss(t)}."


def msg_unwatched_gap(seconds: float, start: datetime, end: datetime) -> str:
    return f"No camera frames for {duration_text(seconds)} ({hhmmss(start)}-{hhmmss(end)})."


def msg_edge_alarm(object_type: str, colour: str, distance_m: float, t: datetime) -> str:
    what = object_type if colour == "unknown" else f"{object_type} ({colour})"
    return f"Edge alarm: {what} {_metres(distance_m)} from the flight start point, {hhmm(t)}."
