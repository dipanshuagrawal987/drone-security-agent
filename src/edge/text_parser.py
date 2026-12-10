"""Parser for typed, free-text frames (the assignment's own input style).

Examples it understands:
    Frame 1: blue truck at gate
    Time 00:01, location: gate
    Frame 7: person near main gate, white car in parking
    Frame 9: no objects

It never crashes: text it cannot understand gives an empty list and a warning.
Typed objects have no pixel box, so each one gets the map position of the
landmark it was placed at ("gate" -> the gate's coordinates). The cloud then
skips the camera maths for these rows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from src.cloud.zones import landmark_position, zone_of
from src.config import get_property_map, get_settings, parse_hhmm
from src.models import Detection

TYPE_WORDS = {
    "car": "car", "cars": "car", "sedan": "car", "suv": "car", "taxi": "car",
    "truck": "truck", "trucks": "truck", "lorry": "truck", "pickup": "truck",
    "van": "van", "vans": "van",
    "bike": "bike", "bikes": "bike", "motorbike": "bike", "motorcycle": "bike",
    "bicycle": "bike", "scooter": "bike",
    "bus": "bus", "buses": "bus",
    "person": "person", "people": "person", "man": "person", "woman": "person",
    "pedestrian": "person", "intruder": "person", "guy": "person", "visitor": "person",
}
COLOUR_WORDS = {"white": "white", "black": "black", "grey": "grey", "gray": "grey",
                "silver": "grey", "red": "red", "blue": "blue", "green": "green",
                "yellow": "yellow", "dark": "dark", "light": "light"}
PREPOSITIONS = ("at", "near", "in", "on", "by", "inside", "outside of", "next to")

_FRAME_RE = re.compile(r"^\s*frame\s*#?\s*(\d+)\s*[:\-]\s*(.*)$", re.I)
_TIME_RE = re.compile(r"time\s*[:=]?\s*(\d{1,2}:\d{2}(?::\d{2})?)", re.I)
_LOCATION_RE = re.compile(r"location\s*[:=]\s*([a-z ]+)", re.I)


@dataclass
class ParsedLine:
    kind: str                                  # frame | time | empty | unknown
    frame_no: int | None = None
    time_text: str | None = None
    location: str | None = None                # landmark word for the drone location
    detections: list[Detection] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _find_landmark(text: str) -> str | None:
    """Longest landmark name contained in the text (so 'main gate' beats 'gate')."""
    t = " " + re.sub(r"[^a-z ]", " ", text.lower()) + " "
    names = sorted(get_property_map()["landmarks"].keys(), key=len, reverse=True)
    for name in names:
        if f" {name} " in t:
            return name
    return None


def _parse_object(phrase: str) -> tuple[Detection | None, str | None]:
    words = re.findall(r"[a-z]+", phrase.lower())
    obj_type = next((TYPE_WORDS[w] for w in words if w in TYPE_WORDS), None)
    if obj_type is None:
        return None, f"no object type found in '{phrase.strip()}'"
    # Colour = a colour word that appears before the type word.
    type_idx = next(i for i, w in enumerate(words) if w in TYPE_WORDS)
    colour = next((COLOUR_WORDS[w] for w in words[:type_idx] if w in COLOUR_WORDS), "unknown")
    landmark = _find_landmark(" ".join(words[type_idx + 1:]))
    if landmark is None:
        return None, f"no known place found in '{phrase.strip()}'"
    return Detection(type=obj_type, colour=colour, confidence=1.0, colour_confidence=1.0,
                     landmark=landmark, landmark_position=landmark_position(landmark)), None


def parse_line(line: str) -> ParsedLine:
    text = (line or "").strip()
    if not text:
        return ParsedLine("empty")
    out = ParsedLine("unknown")
    tm = _TIME_RE.search(text)
    if tm:
        out.kind, out.time_text = "time", tm.group(1)
        loc = _LOCATION_RE.search(text)
        if loc:
            out.location = _find_landmark(loc.group(1)) or loc.group(1).strip()
    fm = _FRAME_RE.match(text) or (_FRAME_RE.search(text) if not tm else None)
    if fm is None and tm:
        # "Time 00:01, location: gate. Frame 3: person at gate" on one line
        m2 = re.search(r"frame\s*#?\s*(\d+)\s*[:\-]\s*(.*)$", text, re.I)
        fm = m2
    if fm:
        out.kind = "frame"
        out.frame_no = int(fm.group(1))
        body = fm.group(2).strip().rstrip(".")
        body = re.split(r";\s*drone over", body, flags=re.I)[0]   # our own render format
        if body.lower() in ("", "no objects", "nothing", "none", "empty"):
            return out
        for phrase in re.split(r",|;| and ", body):
            if not phrase.strip():
                continue
            det, warn = _parse_object(phrase)
            if det:
                out.detections.append(det)
            if warn:
                out.warnings.append(warn)
        return out
    if out.kind == "unknown":
        out.warnings.append(f"could not understand: '{text[:60]}'")
    return out


def parse(text: str) -> list[Detection]:
    """Detections in one line of text (empty list if none / not understood)."""
    return parse_line(text).detections


def parse_text_frames(text: str, base_date: date | None = None,
                      frame_interval_s: float | None = None,
                      default_time: str | None = None) -> tuple[list[dict], list[str]]:
    """Turn a block of typed lines into frame dicts the edge runner understands.

    Timing: a "Time HH:MM" line sets the clock for the following frames. Each
    further "Frame" line without a new Time line is `frame_interval_s` later.
    Going from 23:59 to 00:01 moves to the next day (midnight crossing).
    """
    s = get_settings()
    base_date = base_date or date.fromisoformat(s["scenario"]["date"])
    interval = float(frame_interval_s if frame_interval_s is not None
                     else s["text_mode"]["frame_interval_s"])
    clock = datetime.combine(base_date, parse_hhmm(default_time or s["text_mode"]["default_time"]))
    location: str | None = None
    frames, warnings = [], []
    fresh_time = True            # the next frame uses the clock as-is
    auto_no = 0
    for i, raw in enumerate(text.splitlines(), start=1):
        p = parse_line(raw)
        warnings += [f"line {i}: {w}" for w in p.warnings]
        if p.time_text:
            new = datetime.combine(clock.date(), parse_hhmm(p.time_text))
            if new < clock - timedelta(hours=12):
                new += timedelta(days=1)
            clock, fresh_time = new, True
            if p.location:
                location = p.location
        if p.kind != "frame":
            continue
        if not fresh_time:
            clock += timedelta(seconds=interval)
        fresh_time = False
        auto_no = p.frame_no if p.frame_no is not None else auto_no + 1
        loc_pos = landmark_position(location) if location else None
        frames.append({
            "frame_no": auto_no,
            "time": clock.isoformat(),
            "text": raw.strip(),
            "telemetry_text": {"location": location,
                               "location_zone": zone_of(*loc_pos) if loc_pos else None,
                               "position": loc_pos},
        })
    return frames, warnings
