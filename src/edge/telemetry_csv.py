"""Telemetry CSV: the drone data that comes with a folder of frames (BUILD_SPEC_V3 Section 2).

    <run_folder>/
    ├── frames/          JPEG frames
    └── telemetry.csv    one row per frame

Required columns: image_name, time (ISO), lat, lon, altitude_m (metres above take-off),
heading_deg (0-360, clockwise from north). Optional: camera_pitch_deg.

load_telemetry() checks everything BEFORE any processing and raises TelemetryError
with a plain-English message (never silently continues):
  * every frame has a row and every row has a frame. Frames with no row are only
    accepted when they cover under 1 second in total; their telemetry is then
    interpolated from the neighbouring rows, with a warning.
  * times strictly increase; latitude/longitude in range; altitude 0-500 m (values that
    look like millimetres stop the run and say so); heading 0-360; pitch 0-90.
It returns the rows in file order plus a summary for the console.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REQUIRED = ("image_name", "time", "lat", "lon", "altitude_m", "heading_deg")
OPTIONAL = ("camera_pitch_deg",)
IMAGE_SUFFIXES = {".jpg", ".jpeg"}
MAX_INTERPOLATED_S = 1.0


class TelemetryError(ValueError):
    """A problem with the input, explained in plain English."""


@dataclass
class TelemetryRecord:
    image_name: str
    time: datetime
    lat: float
    lon: float
    altitude_m: float
    heading_deg: float
    camera_pitch_deg: float | None = None
    interpolated: bool = False


@dataclass
class TelemetryInput:
    records: list[TelemetryRecord]
    warnings: list[str] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return (self.records[-1].time - self.records[0].time).total_seconds() if self.records else 0.0

    def summary(self) -> dict:
        r = self.records
        if not r:
            return {"frames": 0}
        dur = self.duration_s
        return {
            "frames": len(r),
            "duration_s": round(dur, 1),
            "frame_rate": round((len(r) - 1) / dur, 2) if dur > 0 else None,
            "altitude_m": (round(min(x.altitude_m for x in r), 1), round(max(x.altitude_m for x in r), 1)),
            "heading_deg": (round(min(x.heading_deg for x in r)), round(max(x.heading_deg for x in r))),
            "start": r[0].time.isoformat(), "end": r[-1].time.isoformat(),
            "interpolated_rows": sum(x.interpolated for x in r),
            "longest_gap_s": round(max(((b.time - a.time).total_seconds() for a, b in zip(r, r[1:])),
                                       default=0.0), 1),
        }


def list_frames(frames_dir: Path) -> list[str]:
    frames_dir = Path(frames_dir)
    if not frames_dir.is_dir():
        raise TelemetryError(f"The frames folder was not found: {frames_dir}")
    names = sorted(p.name for p in frames_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not names:
        raise TelemetryError(f"The frames folder has no JPEG images: {frames_dir}")
    return names


def _float(row: dict, col: str, line: int) -> float:
    try:
        v = float(row[col])
    except (TypeError, ValueError):
        raise TelemetryError(f"Line {line}: '{col}' is not a number ({row.get(col)!r}).") from None
    if math.isnan(v) or math.isinf(v):
        raise TelemetryError(f"Line {line}: '{col}' is not a valid number ({row.get(col)!r}).")
    return v


def _read_rows(csv_path: Path) -> list[TelemetryRecord]:
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise TelemetryError(f"The telemetry file was not found: {csv_path}")
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        header = [h.strip() for h in (reader.fieldnames or [])]
        missing = [c for c in REQUIRED if c not in header]
        if missing:
            raise TelemetryError(
                f"The telemetry file is missing the column(s) {', '.join(missing)}. The header must contain: "
                f"{', '.join(REQUIRED)} (and optionally camera_pitch_deg).")
        out = []
        for line, raw in enumerate(reader, start=2):
            row = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
            if not any(row.values()):
                continue
            try:
                t = datetime.fromisoformat(row["time"])
            except ValueError:
                raise TelemetryError(f"Line {line}: the time {row['time']!r} is not an ISO timestamp "
                                     "(e.g. 2019-08-29T09:17:45.4).") from None
            pitch = row.get("camera_pitch_deg", "")
            out.append(TelemetryRecord(
                image_name=row["image_name"], time=t.replace(tzinfo=None),
                lat=_float(row, "lat", line), lon=_float(row, "lon", line),
                altitude_m=_float(row, "altitude_m", line), heading_deg=_float(row, "heading_deg", line),
                camera_pitch_deg=_float(row, "camera_pitch_deg", line) if pitch else None))
    if not out:
        raise TelemetryError(f"The telemetry file has a header but no rows: {csv_path}")
    return out


def _check_values(rows: list[TelemetryRecord]) -> None:
    for i, r in enumerate(rows):
        if not (-90 <= r.lat <= 90) or not (-180 <= r.lon <= 180) or (r.lat == 0 and r.lon == 0):
            raise TelemetryError(f"{r.image_name}: the GPS position ({r.lat}, {r.lon}) is not valid "
                                 "(latitude -90..90, longitude -180..180, not 0,0).")
        if not (0 <= r.heading_deg <= 360):
            raise TelemetryError(f"{r.image_name}: heading_deg {r.heading_deg} must be between 0 and 360.")
        if r.camera_pitch_deg is not None and not (0 <= r.camera_pitch_deg <= 90):
            raise TelemetryError(f"{r.image_name}: camera_pitch_deg {r.camera_pitch_deg} must be between 0 "
                                 "(horizontal) and 90 (straight down).")
        if i and r.time <= rows[i - 1].time:
            raise TelemetryError(f"Times must strictly increase, but {r.image_name} ({r.time.isoformat()}) is not "
                                 f"after {rows[i - 1].image_name} ({rows[i - 1].time.isoformat()}).")
    alts = [r.altitude_m for r in rows]
    if max(alts) > 500:
        if min(alts) >= 500 and max(alts) / 1000 <= 500:
            raise TelemetryError(
                f"altitude_m goes up to {max(alts):.0f}: this looks like millimetres, not metres "
                f"({min(alts) / 1000:.1f}-{max(alts) / 1000:.1f} m if divided by 1000). Convert the column to metres.")
        raise TelemetryError(f"altitude_m goes up to {max(alts):.0f} m, which is not plausible for this drone "
                             "(0-500 m above take-off).")
    if min(alts) < 0:
        raise TelemetryError(f"altitude_m goes down to {min(alts):.1f} m; it must be 0-500 m above take-off.")


def _interp(a: TelemetryRecord, b: TelemetryRecord, f: float, name: str) -> TelemetryRecord:
    def lin(x, y):
        return x + (y - x) * f
    dh = ((b.heading_deg - a.heading_deg + 180) % 360) - 180          # shortest way round
    pitch = None if a.camera_pitch_deg is None or b.camera_pitch_deg is None else \
        lin(a.camera_pitch_deg, b.camera_pitch_deg)
    return TelemetryRecord(image_name=name, time=a.time + (b.time - a.time) * f, lat=lin(a.lat, b.lat),
                           lon=lin(a.lon, b.lon), altitude_m=lin(a.altitude_m, b.altitude_m),
                           heading_deg=(a.heading_deg + dh * f) % 360, camera_pitch_deg=pitch, interpolated=True)


def load_telemetry(csv_path: Path, frames_dir: Path) -> TelemetryInput:
    """Read, validate and match the telemetry against the frames folder."""
    rows = _read_rows(csv_path)
    names = list_frames(frames_dir)
    dup = [n for n, c in _counts(r.image_name for r in rows).items() if c > 1]
    if dup:
        raise TelemetryError(f"These frames appear more than once in the telemetry file: {', '.join(dup[:5])}"
                             + (f" (+{len(dup) - 5} more)" if len(dup) > 5 else "") + ".")
    frame_set = set(names)
    no_frame = [r.image_name for r in rows if r.image_name not in frame_set]
    if no_frame:
        raise TelemetryError(f"{len(no_frame)} telemetry row(s) have no frame in the folder, e.g. "
                             f"{', '.join(no_frame[:5])}. Every row must name a JPEG in frames/.")
    _check_values(rows)

    # Frames without a row: place them by file name between their neighbours, then interpolate.
    by_name = {r.image_name: r for r in rows}
    missing = [n for n in names if n not in by_name]
    warnings: list[str] = []
    if missing:
        order = names                                            # file-name order for placing them
        pos = {n: i for i, n in enumerate(order)}
        listed = sorted(rows, key=lambda r: pos[r.image_name])
        if [r.image_name for r in listed] != [r.image_name for r in rows]:
            raise TelemetryError("Some frames have no telemetry row, and the file names are not in the same order "
                                 "as the telemetry times, so they cannot be placed. Add a row for: "
                                 f"{', '.join(missing[:5])}.")
        out, total_gap, i = [], 0.0, 0
        for n in order:
            if n in by_name:
                out.append(by_name[n])
                continue
            prev = next((r for r in reversed(out) if not r.interpolated), None)
            nxt_name = next((m for m in order[pos[n] + 1:] if m in by_name), None)
            if prev is None or nxt_name is None:
                raise TelemetryError(f"The frame {n} has no telemetry row and is at the start or end of the run, "
                                     "so it cannot be interpolated. Add a row for it.")
            nxt = by_name[nxt_name]
            run = [m for m in order[pos[prev.image_name] + 1:pos[nxt_name]]]
            k = run.index(n) + 1
            f = k / (len(run) + 1)
            out.append(_interp(prev, nxt, f, n))
            if k == 1:
                total_gap += (nxt.time - prev.time).total_seconds() * len(run) / (len(run) + 1)
        if total_gap >= MAX_INTERPOLATED_S:
            raise TelemetryError(
                f"{len(missing)} frame(s) have no telemetry row, covering about {total_gap:.1f} s (more than "
                f"{MAX_INTERPOLATED_S:.0f} s cannot be guessed). Missing rows for: {', '.join(missing[:5])}"
                + (f" (+{len(missing) - 5} more)" if len(missing) > 5 else "") + ".")
        warnings.append(f"{len(missing)} frame(s) had no telemetry row; their position was interpolated "
                        f"from the neighbouring rows ({total_gap:.2f} s in total): {', '.join(missing[:5])}.")
        rows = out
    return TelemetryInput(records=rows, warnings=warnings)


def _counts(items) -> dict:
    out: dict = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


def write_telemetry(path: Path, records: list[TelemetryRecord], include_pitch: bool = True) -> None:
    """Write telemetry in the input format (full precision, so it reads back exactly)."""
    cols = list(REQUIRED) + (["camera_pitch_deg"] if include_pitch else [])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in records:
            row = [r.image_name, r.time.isoformat(), repr(r.lat), repr(r.lon), repr(r.altitude_m),
                   repr(r.heading_deg)]
            if include_pitch:
                row.append("" if r.camera_pitch_deg is None else repr(r.camera_pitch_deg))
            w.writerow(row)


def drone_speeds(records: list[TelemetryRecord]) -> list[float]:
    """Horizontal drone speed (m/s) at each record, from the neighbouring GPS positions.
    Used to tell hovering from flying (edge and cloud use the same function)."""
    if not records:
        return []
    lat0 = math.radians(records[0].lat)
    pts = [((r.lon - records[0].lon) * 111_320.0 * math.cos(lat0), (r.lat - records[0].lat) * 110_540.0)
           for r in records]
    out = []
    for i in range(len(records)):
        a, b = max(0, i - 1), min(len(records) - 1, i + 1)
        dt = (records[b].time - records[a].time).total_seconds()
        out.append(0.0 if dt <= 0 else math.hypot(pts[b][0] - pts[a][0], pts[b][1] - pts[a][1]) / dt)
    return out
