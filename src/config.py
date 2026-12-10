"""Loads the project configuration.

Two files drive everything:
  * config/settings.yaml       - every threshold and tunable number
  * config/auair_sessions.yaml - per AU-AIR session: the flight start point
                                 (reference point) and the calibrated camera

settings.yaml is read once and cached. Code that needs slightly different
settings (for example a test) asks for a copy with overrides, so the shared
settings are never changed by accident.
"""
from __future__ import annotations

import copy
import os
from datetime import datetime, time
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Folder layout (all paths are relative to the repository root, so the app
# works no matter which folder it is started from).
ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
RUNS_DIR = Path(os.environ.get("DRONE_RUNS_DIR") or DATA_DIR / "runs")   # data/runs/<session>/<stage>/...
# (DRONE_RUNS_DIR lets the dashboard test read runs made in a temporary folder.)
CACHE_DIR = DATA_DIR / "ai_cache"           # Gemini answers, reused (committed; BUILD_SPEC_V2 10)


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


SESSIONS_FILE = CONFIG_DIR / "auair_sessions.yaml"


def get_auair_sessions(path: Path | None = None) -> dict:
    """Per-session settings written by scripts/calibrate_pitch.py:
    {session: {"reference_point": {...}, "pitch_deg": ..., "hfov_deg": ..., ...}}."""
    p = Path(path) if path else SESSIONS_FILE
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data.get("sessions", {}) or {}


def session_config(session: str, path: Path | None = None) -> dict:
    """Settings for one AU-AIR session. Raises a clear error if it was never calibrated."""
    sessions = get_auair_sessions(path)
    if session not in sessions:
        raise KeyError(f"session {session} is not in config/auair_sessions.yaml; "
                       f"run: python scripts/calibrate_pitch.py --session {session}")
    return sessions[session]


# ---------------------------------------------------------------------------
# Small time helpers shared by many modules
# ---------------------------------------------------------------------------

def parse_hhmm(text: str) -> time:
    """'23:00' or '23:00:05' -> datetime.time."""
    parts = [int(p) for p in text.strip().split(":")]
    while len(parts) < 3:
        parts.append(0)
    return time(parts[0], parts[1], parts[2])


def time_in_window(t: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    """True if the clock time of t lies in [start, end), handling midnight wrap."""
    s, e, c = parse_hhmm(start_hhmm), parse_hhmm(end_hhmm), t.time()
    if s <= e:
        return s <= c < e
    return c >= s or c < e


def in_after_hours(t: datetime, settings: dict | None = None) -> bool:
    """True if t falls in the configured "demo after-hours window"."""
    s = settings or get_settings()
    return time_in_window(t, s["after_hours"]["start"], s["after_hours"]["end"])


def after_hours_text(settings: dict | None = None) -> str:
    """'demo after-hours window 09:15-09:20', for messages and reasons."""
    s = settings or get_settings()
    a = s["after_hours"]
    return f"{a.get('label', 'demo after-hours window')} {a['start']}-{a['end']}"


def as_dict(obj: Any) -> Any:
    """Pydantic model (or list of them) -> plain JSON-friendly data."""
    if isinstance(obj, list):
        return [as_dict(o) for o in obj]
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return obj
