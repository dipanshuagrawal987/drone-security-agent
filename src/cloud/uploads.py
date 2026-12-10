"""Uploaded runs: the package the laptop pushes, as the cloud reads it (BUILD_SPEC_V3 Sections 4 and 7).

    data/uploads/<name>/
    ├── manifest.json        what was run: input, detector, device, speed, Gemini, app version
    ├── edge_rows.csv.gz     raw facts from the edge, one row per detection, NO object IDs
    ├── telemetry.csv        the validated, normalised telemetry (camera pitch filled in)
    ├── edge_alarms.jsonl    alarms the edge's offline backup rule raised (may be empty)
    ├── descriptions.json    Gemini's short description of detections, keyed by row_id
    ├── thumbs/              frames with the YOLO boxes drawn (no IDs) + index.json
    ├── keyframes/           the numbered frames Gemini was shown
    └── crops/               one small image per described detection

This module only reads files (csv, gzip, json): it runs on Streamlit Cloud, which has no
OpenCV and no YOLO. The writer is src/edge/upload_package.py on the laptop.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from src.config import DATA_DIR
from src.edge.telemetry_csv import TelemetryRecord, drone_speeds
from src.models import Box, EdgeAlarm, TelemetryRow, UploadRow

UPLOADS_DIR = DATA_DIR / "uploads"
EDGE_ROW_COLUMNS = ["row_id", "frame_no", "time", "object_type", "colour", "confidence",
                    "box_x", "box_y", "box_w", "box_h"]
TELEMETRY_COLUMNS = ["image_name", "time", "lat", "lon", "altitude_m", "heading_deg", "camera_pitch_deg"]


@dataclass
class UploadedRun:
    name: str
    folder: Path
    manifest: dict
    rows: list[UploadRow]
    telemetry: list[TelemetryRow]
    alarms: list[EdgeAlarm] = field(default_factory=list)
    descriptions: list[dict] = field(default_factory=list)

    @property
    def origin(self) -> dict:
        """The flight start point: the first telemetry row's GPS position."""
        return {"lat": self.telemetry[0].lat, "lon": self.telemetry[0].lon, "label": "flight start point"}


def list_runs(base: Path | None = None) -> list[dict]:
    """Uploaded runs with a manifest.json, newest first."""
    base = Path(base or UPLOADS_DIR)
    out = []
    for m in base.glob("*/manifest.json") if base.exists() else []:
        try:
            man = json.loads(m.read_text(encoding="utf-8"))
        except ValueError:
            continue
        out.append({"name": m.parent.name, "folder": m.parent, "created": man.get("created", ""), "manifest": man})
    return sorted(out, key=lambda r: r["created"], reverse=True)


def manifest_hash(folder: Path) -> str:
    """Changes whenever the run package changes (cache key for the cloud reasoning)."""
    h = hashlib.sha256()
    for name in ("manifest.json", "edge_rows.csv.gz", "telemetry.csv", "descriptions.json", "edge_alarms.jsonl"):
        p = Path(folder) / name
        if p.exists():
            h.update(name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def read_telemetry_records(path: Path) -> list[TelemetryRecord]:
    with open(path, newline="", encoding="utf-8") as fh:
        out = []
        for r in csv.DictReader(fh):
            p = r.get("camera_pitch_deg") or ""
            out.append(TelemetryRecord(image_name=r["image_name"], time=datetime.fromisoformat(r["time"]),
                                       lat=float(r["lat"]), lon=float(r["lon"]), altitude_m=float(r["altitude_m"]),
                                       heading_deg=float(r["heading_deg"]),
                                       camera_pitch_deg=float(p) if p else None))
        return out


def telemetry_rows(records: list[TelemetryRecord], hover_max_mps: float) -> list[TelemetryRow]:
    speeds = drone_speeds(records)
    return [TelemetryRow(time=r.time, frame_no=i, lat=r.lat, lon=r.lon, altitude_m=r.altitude_m,
                         heading_deg=r.heading_deg, pitch_deg=float(r.camera_pitch_deg or 0.0),
                         state="hovering" if v < hover_max_mps else "flying")
            for i, (r, v) in enumerate(zip(records, speeds))]


def read_edge_rows(path: Path, telemetry: list[TelemetryRow]) -> list[UploadRow]:
    """Edge rows joined with the drone's telemetry at their frame (as the edge uploaded them)."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        out = []
        for r in csv.DictReader(fh):
            tel = telemetry[int(r["frame_no"])]
            out.append(UploadRow(
                row_id=r["row_id"], time=datetime.fromisoformat(r["time"]), frame_no=int(r["frame_no"]),
                object_type=r["object_type"], colour=r["colour"], confidence=float(r["confidence"]),
                drone_lat=tel.lat, drone_lon=tel.lon, altitude_m=tel.altitude_m, heading_deg=tel.heading_deg,
                pitch_deg=tel.pitch_deg,
                box=Box(x=float(r["box_x"]), y=float(r["box_y"]), w=float(r["box_w"]), h=float(r["box_h"]))))
        return out


def load_run(folder: Path, settings: dict) -> UploadedRun:
    folder = Path(folder)
    mp = folder / "manifest.json"                 # written last on the laptop, so it may not exist yet
    manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    records = read_telemetry_records(folder / "telemetry.csv")
    tel = telemetry_rows(records, float(settings["auair"]["hovering_max_speed_mps"]))
    rows = read_edge_rows(folder / "edge_rows.csv.gz", tel)
    alarms = []
    ap = folder / "edge_alarms.jsonl"
    if ap.exists():
        alarms = [EdgeAlarm(**json.loads(line)) for line in ap.read_text(encoding="utf-8").splitlines() if line.strip()]
    desc = []
    dp = folder / "descriptions.json"
    if dp.exists():
        desc = json.loads(dp.read_text(encoding="utf-8")).get("descriptions", [])
    return UploadedRun(name=folder.name, folder=folder, manifest=manifest, rows=rows, telemetry=tel,
                       alarms=alarms, descriptions=desc)


def descriptions_by_object(descriptions: list[dict], row_object: dict[str, str]) -> dict[str, list[dict]]:
    """Map Gemini's descriptions (keyed by edge row_id) onto the cloud's object IDs.
    Rows the cloud did not place on the ground (no object ID) are left out."""
    out: dict[str, list[dict]] = {}
    for d in sorted(descriptions, key=lambda d: d.get("time", "")):
        oid = row_object.get(d["row_id"])
        if oid:
            out.setdefault(oid, []).append({**d, "object_id": oid})
    return out
