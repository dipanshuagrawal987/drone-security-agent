"""All human-readable strings in one place, matching the assignment's format.

Brief examples:
    Log:    "Blue truck spotted at garage, 12:00."
    Alert:  "Person loitering at main gate, 00:01."
    Query:  "show all truck events"  -> one line per event, in time order
"""
from __future__ import annotations

from datetime import datetime

from src.cloud.zones import zone_label
from src.config import get_settings
from src.models import Event

CLOTHING = {"dark": "dark clothing", "light": "light clothing"}


def hhmm(t: datetime) -> str:
    return t.strftime("%H:%M")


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
    s = settings or get_settings()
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


# -- log / event lines -------------------------------------------------------

def log_line(name: str, zone: str, t: datetime) -> str:
    """'Blue truck spotted at garage, 19:42.'"""
    return f"{name} spotted at {zone_label(zone)}, {hhmm(t)}."


def event_line(ev: Event, settings: dict | None = None) -> str:
    name = display_name(ev.object_id, settings)
    z = zone_label(ev.zone)
    if ev.type in ("IN", "OUT"):
        verb = "entered" if ev.type == "IN" else "left"
        if ev.inferred and ev.window_start and ev.window_end:
            return (f"{name} {verb} between {hhmm(ev.window_start)} and {hhmm(ev.window_end)} "
                    f"(not observed directly).")
        where = f"at {z}" if ev.type == "IN" else f"from {z}"
        return f"{name} {verb} {where}, {hhmm(ev.time)}."
    mins = round((ev.duration_s or 0) / 60)
    if ev.type == "PARKED":
        return f"{name} parked at {z}, {hhmm(ev.time)} ({mins} min)."
    return f"{name} loitering at {z}, {hhmm(ev.time)} ({mins} min)."


def events_report(events: list[Event], settings: dict | None = None) -> list[str]:
    """One line per event, sorted by time (answer to 'show all truck events')."""
    return [event_line(e, settings) for e in sorted(events, key=lambda e: (e.time, e.object_id))]


# -- alert messages (one function per rule) ------------------------------------

def msg_night_entry(name: str, zone: str, t: datetime) -> str:
    return f"{name} entered at {zone_label(zone)}, {hhmm(t)}."


def msg_night_entry_inferred(name: str, start: datetime, end: datetime) -> str:
    return f"{name} entered between {hhmm(start)} and {hhmm(end)}."


def msg_person_loiter(zone: str, t: datetime) -> str:
    return f"Person loitering at {zone_label(zone)}, {hhmm(t)}."


def msg_vehicle_loiter(name: str, zone: str, minutes: int, t: datetime) -> str:
    return f"{name} idling at {zone_label(zone)} for {minutes} min, {hhmm(t)}."


def msg_restricted(name: str, t: datetime) -> str:
    return f"{name} in restricted area, {hhmm(t)}."


def msg_repeat_entry(name: str, n: int, t: datetime) -> str:
    return f"{name} entered {n} times today (latest {hhmm(t)})."


def msg_double_in(name: str, t: datetime) -> str:
    return f"{name} entered twice without leaving, {hhmm(t)}. Possible second vehicle."


def msg_gate_unwatched(minutes: int, start: datetime, end: datetime) -> str:
    return f"Main gate unwatched for {minutes} min ({hhmm(start)}-{hhmm(end)})."
