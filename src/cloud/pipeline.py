"""One full run on an AU-AIR session: edge -> cloud -> run database + thumbnails.

    run_session("20190829091111", "A")   # Stage A: the dataset's labelled boxes

writes, in data/runs/<session>/<stage folder>/ (stage folder A_annotated or B_yolo):

    cloud.db            sightings, coverage, alerts, meta (src/cloud/db.py)
    track.json          the drone's position for every processed frame
    report.json         the run report (also stored in the database's meta table)
    edge_rows.csv.gz    every uploaded row (box, type, colour, confidence) + its object ID
    edge_alarms.jsonl   alarms the edge raised on its own (works offline)
    thumbs/*.jpg        small frames with boxes and object IDs, plus thumbs/index.json

The reasoning chain itself is src/cloud/chain.py, the same code the tests
and scripts/plot_tracks.py use. Real timestamps are kept (no time shift).

Offline replay note: the run processes the whole recorded flight. Movement
uses a centred 2-second smoothing window, so on a live drone each event would
be known about 1 s after its timestamp.
"""
from __future__ import annotations

import csv
import gzip
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.cloud.camera import CameraModel
from src.cloud.chain import run_chain
from src.cloud.coverage import build_coverage
from src.cloud.db import CloudDB
from src.cloud.georef import gps_to_local
from src.config import RUNS_DIR, get_settings, session_config
from src.edge.auair_source import AuairDataset
from src.edge.backup_rule import BackupRule
from src.edge.edge_runner import EdgeStats, run_edge

STAGES = {"A": "A_annotated", "B": "B_yolo"}
EDGE_ROWS_FILE = "edge_rows.csv.gz"
EDGE_ROWS_COLUMNS = ["row_id", "frame_no", "time", "object_type", "colour", "confidence",
                     "box_x", "box_y", "box_w", "box_h", "object_id"]


def write_edge_rows(path: Path, rows, row_object: dict[str, str]) -> None:
    """Every row the edge uploaded, with its box, and the object ID the cloud gave it
    (empty when the row was not placed on the ground). Used by the Stage A vs B comparison."""
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(EDGE_ROWS_COLUMNS)
        for r in sorted(rows, key=lambda r: (r.time, r.row_id)):
            b = r.box
            w.writerow([r.row_id, r.frame_no, r.time.isoformat(), r.object_type, r.colour, round(r.confidence, 3),
                        round(b.x, 1), round(b.y, 1), round(b.w, 1), round(b.h, 1), row_object.get(r.row_id, "")])


def read_edge_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        out = []
        for r in csv.DictReader(fh):
            for k in ("confidence", "box_x", "box_y", "box_w", "box_h"):
                r[k] = float(r[k])
            r["frame_no"] = int(r["frame_no"])
            out.append(r)
        return out
STAGE_LABELS = {"A": "A: annotated boxes", "B": "B: YOLO detections"}


def run_dir(session: str, stage: str, base: Path | None = None) -> Path:
    return Path(base or RUNS_DIR) / session / STAGES[stage]


def make_detector(stage: str, settings: dict):
    if stage == "A":
        from src.edge.detector import GroundTruthDetector
        return GroundTruthDetector()
    if stage == "B":
        from src.edge.detector import yolo_from_settings
        return yolo_from_settings(settings)
    raise ValueError(f"unknown stage {stage!r}; use A or B")


def run_session(session: str, stage: str = "A", settings: dict | None = None,
                dataset: AuairDataset | None = None, out_base: Path | None = None,
                max_frames: int | None = None, thumbnails: bool = True, detector=None,
                session_cfg: dict | None = None) -> tuple[CloudDB, dict]:
    """Run edge + cloud on one session and write the run folder. Returns (db, report)."""
    s = settings or get_settings()
    ds = dataset or AuairDataset(settings=s)
    sc = session_cfg or session_config(session)
    origin = sc["reference_point"]
    cam = CameraModel(s["camera"]["width"], s["camera"]["height"], sc["hfov_deg"], s["camera"]["max_range_m"])
    det = detector or make_detector(stage, s)
    out = run_dir(session, stage, out_base)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Edge: senses only (detector + colour), plus the offline backup rule.
    frames = list(ds.iter_frames(session, end_index=max_frames, with_annotations=(stage == "A"),
                                 pitch_deg=sc["pitch_deg"]))
    alarm_path = out / "edge_alarms.jsonl"
    if alarm_path.exists():
        alarm_path.unlink()
    edge = EdgeStats()
    batches = list(run_edge(frames, det, ds, settings=s,
                            backup=BackupRule(s, origin, cam, alarm_path=alarm_path), stats=edge))

    # 2. Cloud: positions -> IDs -> movement -> events -> alerts; camera coverage.
    t1 = time.perf_counter()
    res = run_chain(batches, s, origin, cam)
    telemetry = sorted((tr for b in batches for tr in b.telemetry), key=lambda r: r.time)
    coverage = build_coverage(telemetry, s, origin, cam)
    cloud_s = time.perf_counter() - t1

    # 3. Store.
    db = CloudDB(out / "cloud.db", fresh=True)
    db.bulk_mode()
    db.insert_sightings(res.sightings)
    db.insert_coverage(coverage)
    for a in res.alerts:
        a.id = db.insert_alert(a)
    track_rows = []
    for f in frames:
        x, y = gps_to_local(f.telemetry.lat, f.telemetry.lon, origin)
        track_rows.append([f.seq, f.time.isoformat(), f.image_name, round(x, 2), round(y, 2),
                           round(f.telemetry.altitude_m, 2), round(f.telemetry.heading_deg, 1),
                           f.telemetry.state])
    write_edge_rows(out / EDGE_ROWS_FILE, [r for b in batches for r in b.rows], res.row_object)
    (out / "track.json").write_text(json.dumps({
        "columns": ["frame_no", "time", "image_name", "x_m", "y_m", "altitude_m", "heading_deg", "state"],
        "rows": track_rows}), encoding="utf-8")

    # 4. Thumbnails (needs the images: laptop only).
    thumbs = {}
    if thumbnails:
        from src.cloud.thumbnails import write_thumbnails
        rows_by_frame = defaultdict(list)
        for b in batches:
            for r in b.rows:
                rows_by_frame[r.frame_no].append(r)
        thumbs = write_thumbnails(out, frames, rows_by_frame, res.row_object, res.alerts, res.events, ds, s)

    ids = {x.object_id for x in res.sightings}
    gaps = [(a.end_t, b.start_t) for a, b in zip(coverage, coverage[1:]) if b.start_t > a.end_t]
    report = {
        "session": session,
        "stage": stage,
        "stage_label": STAGE_LABELS[stage],
        "role": sc.get("role"),
        "detector": det.name,
        "detector_weights": getattr(det, "weights", None),
        "detector_device": getattr(det, "device_note", None),
        "detector_settings": ({"min_confidence": det.min_confidence, "nms_iou": det.nms_iou, "imgsz": det.imgsz,
                               "batch_size": det.batch_size} if det.name == "yolo" else None),
        "data_start": frames[0].time.isoformat() if frames else None,
        "data_end": frames[-1].time.isoformat() if frames else None,
        "frames_processed": edge.frames_processed,
        "detections": edge.detections,
        "detections_by_type": dict(edge.by_type),
        "colour_unknown_share": round(edge.colour_unknown / edge.detections, 3) if edge.detections else None,
        "rows_uploaded": edge.rows_sent,
        "rows_not_placed": {"cut_off_by_frame_edge": res.rows_cut_off, "beyond_max_range": res.rows_too_far,
                            "too_wide_for_type": res.rows_implausible, "above_horizon": res.rows_off_ground},
        "sightings": len(res.sightings),
        "objects": len(ids),
        "objects_by_type": dict(Counter(i.split("-")[0] for i in ids)),
        "events": len(res.events),
        "events_by_type": dict(Counter(e.type for e in res.events)),
        "alerts": len(res.alerts),
        "alerts_by_rule": dict(Counter(a.rule_id for a in res.alerts)),
        "alerts_by_severity": dict(Counter(a.severity for a in res.alerts)),
        "edge_alarms": len(res.edge_alarms),
        "coverage_intervals": len(coverage),
        "frame_gaps": len(gaps),
        "longest_gap_s": round(max(((b - a).total_seconds() for a, b in gaps), default=0.0), 1),
        "grouping": res.grouping_stats,
        "edge_frames_per_s": round(edge.frames_per_s, 1),
        "cloud_seconds": round(cloud_s, 1),
        "total_seconds": round(time.perf_counter() - t0, 1),
        **thumbs,
    }
    meta = {"session": session, "stage": stage, "stage_label": STAGE_LABELS[stage], "role": sc.get("role"),
            "reference_point": origin, "pitch_deg": sc["pitch_deg"], "hfov_deg": sc["hfov_deg"],
            "data_start": report["data_start"], "data_end": report["data_end"], "track_file": "track.json",
            "report": report}
    for k, v in meta.items():
        db.set_meta(k, v)
    db.commit()
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return db, report
