"""Loads the project configuration.

Two files drive everything:
  * config/settings.yaml      - every threshold and tunable number
  * config/property_map.json  - the zones (polygons in metres) and named landmarks

They are read once and cached. Code that needs slightly different settings
(for example the "Try your own frames" tab) asks for a copy with overrides,
so the shared settings are never changed by accident.
"""
from __future__ import annotations

import copy
import json
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Folder layout (all paths are relative to the repository root, so the app
# works no matter which folder it is started from).
ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
SCENARIOS_DIR = DATA_DIR / "scenarios"
CACHE_DIR = DATA_DIR / "cache"
DEMO_DIR = DATA_DIR / "demo"


@lru_cache(maxsize=1)
def _load_settings_file() -> dict:
    with open(CONFIG_DIR / "settings.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _deep_merge(base: dict, extra: dict) -> dict:
    """Return base updated with extra, merging nested dictionaries."""
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def get_settings(overrides: dict | None = None) -> dict:
    """Settings as a plain nested dict. Always a fresh copy, safe to modify."""
    return _deep_merge(_load_settings_file(), overrides or {})


@lru_cache(maxsize=1)
def get_property_map() -> dict:
    with open(CONFIG_DIR / "property_map.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Small time helpers shared by many modules
# ---------------------------------------------------------------------------

def parse_hhmm(text: str) -> time:
    """'23:00' or '23:00:05' -> datetime.time."""
    parts = [int(p) for p in text.strip().split(":")]
    while len(parts) < 3:
        parts.append(0)
    return time(parts[0], parts[1], parts[2])


def scenario_bounds(settings: dict | None = None) -> tuple[datetime, datetime]:
    """Start and end of the simulated night as full datetimes.

    The end time is on the next day when it is earlier than the start time
    (18:00 -> 02:00 crosses midnight).
    """
    s = settings or get_settings()
    day = date.fromisoformat(s["scenario"]["date"])
    start = datetime.combine(day, parse_hhmm(s["scenario"]["start"]))
    end = datetime.combine(day, parse_hhmm(s["scenario"]["end"]))
    if end <= start:
        end += timedelta(days=1)
    return start, end


def time_in_window(t: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    """True if the clock time of t lies in [start, end), handling midnight wrap."""
    s, e, c = parse_hhmm(start_hhmm), parse_hhmm(end_hhmm), t.time()
    if s <= e:
        return s <= c < e
    return c >= s or c < e


def is_night(t: datetime, settings: dict | None = None) -> bool:
    s = settings or get_settings()
    return time_in_window(t, s["night_window"]["start"], s["night_window"]["end"])


def anchor_time(hhmm: str, settings: dict | None = None) -> datetime:
    """Turn a clock time like '00:55' into a full datetime inside the scenario.

    Times earlier than the scenario start are taken to be after midnight.
    """
    start, _ = scenario_bounds(settings)
    t = datetime.combine(start.date(), parse_hhmm(hhmm))
    if t < start:
        t += timedelta(days=1)
    return t


def as_dict(obj: Any) -> Any:
    """Pydantic model (or list of them) -> plain JSON-friendly data."""
    if isinstance(obj, list):
        return [as_dict(o) for o in obj]
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj
