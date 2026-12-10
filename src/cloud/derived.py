"""Everything recomputed from a run database on demand (not stored).

The database keeps only sightings, coverage, alerts and meta. Movement
(speed, direction, distance), events, the drone track and the thumbnail list
are derived here from those plus two small files next to the database:

    data/runs/<session>/<stage>/cloud.db
    data/runs/<session>/<stage>/track.json        one row per processed frame (drone position)
    data/runs/<session>/<stage>/thumbs/index.json which frames have a thumbnail, and why

The result is cached per database version, so the dashboard and the agents
can call get_derived(db) as often as they like.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from src.cloud.coverage import CoverageIndex
from src.cloud.motion import MotionResult, all_events, analyse_all
from src.config import ROOT
from src.models import Event


@dataclass
class TrackFrame:
    frame_no: int                 # position in time order within the session (seq)
    time: datetime
    image_name: str
    x_m: float                    # drone position, metres east / north of the flight start point
    y_m: float
    altitude_m: float
    heading_deg: float
    state: str


@dataclass
class Derived:
    motion: dict[str, MotionResult]
    events: list[Event]
    coverage: CoverageIndex
    track: list[TrackFrame]
    thumbs: dict[int, dict] = field(default_factory=dict)   # frame_no -> {"file": ..., "reasons": [...]}
    run_dir: Path | None = None
    thumbs_dir: Path | None = None           # default: run_dir/thumbs (uploaded runs: inside their package)

    def thumb_path(self, frame_no: int) -> Path | None:
        info = self.thumbs.get(frame_no)
        folder = self.thumbs_dir or (self.run_dir / "thumbs" if self.run_dir else None)
        if not info or folder is None:
            return None
        p = folder / info["file"]
        return p if p.exists() else None


def run_dir_of(db) -> Path:
    return Path(db.path).parent


def _resolve(rel: str | None, base: Path) -> Path | None:
    if not rel:
        return None
    p = Path(rel)
    if p.is_absolute():
        return p
    return base / p if (base / p).exists() else ROOT / p


def load_track(path: Path | None) -> list[TrackFrame]:
    if path is None or not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    cols = data["columns"]
    out = []
    for row in data["rows"]:
        r = dict(zip(cols, row))
        out.append(TrackFrame(frame_no=int(r["frame_no"]), time=datetime.fromisoformat(r["time"]),
                              image_name=r["image_name"], x_m=r["x_m"], y_m=r["y_m"],
                              altitude_m=r["altitude_m"], heading_deg=r["heading_deg"], state=r["state"]))
    return out


def compute(db) -> Derived:
    settings = db.settings
    base = run_dir_of(db)
    data_end = db.get_meta("data_end")
    data_end = datetime.fromisoformat(data_end) if data_end else None
    motion = analyse_all(db.sightings(), settings, data_end)
    tdir = Path(db.get_meta("thumbs_dir")) if db.get_meta("thumbs_dir") else base / "thumbs"
    thumbs_file = tdir / "index.json"
    thumbs = {}
    if thumbs_file.exists():
        thumbs = {int(k): v for k, v in json.loads(thumbs_file.read_text(encoding="utf-8")).items()}
    return Derived(motion=motion, events=all_events(motion), coverage=CoverageIndex(db.coverage()),
                   track=load_track(_resolve(db.get_meta("track_file", "track.json"), base)),
                   thumbs=thumbs, run_dir=base, thumbs_dir=tdir)


_CACHE: dict[tuple, Derived] = {}


def get_derived(db) -> Derived:
    key = (str(db.path), db.version, id(db))
    d = _CACHE.get(key)
    if d is None:
        if len(_CACHE) > 8:
            _CACHE.clear()
        d = _CACHE[key] = compute(db)
    return d
