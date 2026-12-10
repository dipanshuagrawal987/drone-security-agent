"""The edge part of scripts/run_folder.py: validate input, sense with YOLO, write the run package.

Kept apart from the script so the tests can run it with a stand-in detector.
"""
from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.cloud.camera import CameraModel
from src.cloud.uploads import UPLOADS_DIR
from src.config import ROOT
from src.edge.backup_rule import BackupRule
from src.edge.edge_runner import EdgeStats, run_edge
from src.edge.folder_source import FolderSource
from src.edge.telemetry_csv import TelemetryInput, load_telemetry
from src.edge.upload_package import (folder_mb, write_edge_rows, write_normalised_telemetry, write_thumbs)
from src.tools import console as C


def default_name(frames_dir: Path) -> str:
    base = Path(frames_dir).resolve()
    base = base.parent if base.name.lower() == "frames" else base
    return f"{clean_name(base.name)}_{datetime.now():%Y%m%d-%H%M}"


def clean_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_-")
    return n[:60] or "run"


def git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                           timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def validate(frames_dir: Path, telemetry_csv: Path, show: bool = True) -> TelemetryInput:
    t = load_telemetry(telemetry_csv, frames_dir)          # raises TelemetryError with a plain message
    if show:
        s = t.summary()
        C.info(f"frames:      {s['frames']} JPEGs in {Path(frames_dir)}")
        C.info(f"telemetry:   {Path(telemetry_csv).name} ({s['frames']} rows)")
        gap = (f", longest gap {s['longest_gap_s']} s with no frames" if s["longest_gap_s"] > 1 else "")
        C.info(f"time:        {s['start'][:19].replace('T', ' ')} to {s['end'][11:19]}  "
               f"({s['duration_s']} s, {s['frame_rate']} frames/s on average{gap})")
        C.info(f"altitude:    {s['altitude_m'][0]}-{s['altitude_m'][1]} m above take-off")
        C.info(f"heading:     {s['heading_deg'][0]}-{s['heading_deg'][1]} degrees")
        for w in t.warnings:
            C.warn(w)
        C.ok("input is valid")
    return t


def sense(frames_dir: Path, telemetry: TelemetryInput, package: Path, settings: dict, detector=None,
          max_frames: int | None = None, show: bool = True) -> dict:
    """YOLO + colour on every frame (the existing Stage B edge), then the run package files.
    Returns facts for the manifest and the next steps."""
    source = FolderSource(frames_dir, telemetry, settings)
    if detector is None:
        from src.edge.detector import yolo_from_settings
        detector = yolo_from_settings(settings)
    device = getattr(detector, "device_note", "")
    frames = list(source.iter_frames(max_frames))
    first = frames[0].telemetry
    origin = {"lat": first.lat, "lon": first.lon, "label": "flight start point"}
    cam = CameraModel(settings["camera"]["width"], settings["camera"]["height"], source.hfov_deg,
                      settings["camera"]["max_range_m"])
    package.mkdir(parents=True, exist_ok=False)
    if show:
        C.info(f"detector:    {getattr(detector, 'weights', detector.name)} on {device or 'this computer'}")
        C.info(f"camera:      pitch {source.default_pitch:.0f} deg ({source.pitch_source}), "
               f"field of view {source.hfov_deg:.0f} deg")
    if hasattr(detector, "detect_batch"):          # warm the GPU up so the speed shown is the real one
        detector.detect_batch(frames[:1], [source.read_image(frames[0].image_name)])
    stats = EdgeStats()
    bar = C.Progress(len(frames)) if show else None
    rows = []
    backup = BackupRule(settings, origin, cam, alarm_path=package / "edge_alarms.jsonl")
    for batch in run_edge(frames, detector, source, settings=settings, backup=backup, stats=stats):
        rows.extend(batch.rows)
        if bar:
            bar.update(stats.frames_processed, f"| {stats.detections} detections")
    by_type = Counter(r.object_type for r in rows)
    if show:
        C.ok(f"{stats.frames_processed} frames, {len(rows)} detections "
             f"({', '.join(f'{t} {n}' for t, n in by_type.most_common()) or 'none'}), "
             f"{stats.frames_per_s:.1f} frames/s; edge alarms {stats.alarms}")
    write_edge_rows(package / "edge_rows.csv.gz", rows)
    write_normalised_telemetry(package / "telemetry.csv", telemetry.records[:len(frames)], source.pitch_of)
    u = settings["upload"]
    n_thumbs = write_thumbs(package, frames, rows, source, cap=int(u["thumbs_cap"]),
                            width_px=int(u["thumb_width_px"]))
    return {"frames": frames, "rows": rows, "source": source, "stats": stats, "by_type": dict(by_type),
            "device": device, "detector": detector, "thumbnails": n_thumbs, "origin": origin}


def write_manifest(package: Path, name: str, frames_dir: Path, telemetry_csv: Path, telemetry: TelemetryInput,
                   sensed: dict, describe_info: dict | None = None) -> dict:
    s = telemetry.summary()
    st = sensed["stats"]
    det = sensed["detector"]
    frames = sensed["frames"]
    manifest = {
        "name": name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "input": {"frames_folder": str(Path(frames_dir)), "telemetry_file": Path(telemetry_csv).name,
                  "frame_count": len(frames),
                  "duration_s": round((frames[-1].time - frames[0].time).total_seconds(), 1),
                  "start": frames[0].time.isoformat(), "end": frames[-1].time.isoformat(),
                  "frame_rate": s.get("frame_rate"), "altitude_m": s.get("altitude_m"),
                  "interpolated_rows": s.get("interpolated_rows", 0)},
        "camera": {"pitch_deg": sensed["source"].default_pitch, "pitch_source": sensed["source"].pitch_source,
                   "hfov_deg": sensed["source"].hfov_deg, "image_size": list(sensed["source"].image_size()),
                   "au_air_session": sensed["source"].session},
        "detector": {"name": det.name, "model": getattr(det, "weights", det.name),
                     "settings": ({"min_confidence": det.min_confidence, "nms_iou": det.nms_iou, "imgsz": det.imgsz}
                                  if det.name == "yolo" else None),
                     "device": sensed["device"]},
        "edge": {"frames_per_s": round(st.frames_per_s, 1), "detections": st.detections,
                 "detections_by_type": sensed["by_type"], "colour_unknown": st.colour_unknown,
                 "edge_alarms": st.alarms, "seconds": round(st.seconds, 1)},
        "thumbnails": sensed["thumbnails"],
        "gemini": describe_info or {"status": "not run"},
        "app_version": git_commit(),
    }
    (package / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def package_dir(name: str, base: Path | None = None) -> Path:
    return Path(base or UPLOADS_DIR) / name


def check_size(package: Path, settings: dict) -> tuple[bool, str]:
    u = settings["upload"]
    total = folder_mb(package)
    big = [p for p in package.rglob("*") if p.is_file() and p.stat().st_size > float(u["max_file_mb"]) * 1e6]
    if total > float(u["max_package_mb"]):
        return False, f"the run package is {total:.1f} MB (limit {u['max_package_mb']} MB)"
    if big:
        return False, f"{big[0].name} is larger than {u['max_file_mb']} MB"
    return True, f"{total:.1f} MB"
