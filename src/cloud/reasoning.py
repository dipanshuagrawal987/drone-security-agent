"""The cloud's reasoning, from raw edge facts to a run database (BUILD_SPEC_V3 Section 7).

    run_cloud(edge_rows, telemetry, settings) -> CloudDB

edge rows (type, colour, confidence, box, drone pose) + telemetry
  -> ground positions (camera maths) -> object IDs (grouping) -> movement and events
  -> alert rules -> camera coverage -> a SQLite run database (+ track.json next to it).

Used by both paths, so there is one copy of the logic:
  * scripts/run_auair.py: AU-AIR reference runs on the laptop (src/cloud/pipeline.py)
  * the dashboard: runs uploaded by scripts/run_folder.py, reasoned on Streamlit Cloud
This module needs no OpenCV, YOLO or dataset.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from src.cloud.camera import CameraModel
from src.cloud.chain import ChainResult, run_chain
from src.cloud.coverage import build_coverage
from src.cloud.db import CloudDB
from src.cloud.georef import gps_to_local
from src.cloud.uploads import descriptions_by_object
from src.models import Batch, EdgeAlarm, TelemetryRow, UploadRow


def run_cloud(edge_rows: list[UploadRow], telemetry: list[TelemetryRow], settings: dict,
              out_dir: Path | None = None, origin: dict | None = None, hfov_deg: float | None = None,
              image_size: tuple[int, int] | None = None, edge_alarms: list[EdgeAlarm] = (),
              image_names: list[str] | None = None, descriptions: list[dict] | None = None,
              meta: dict | None = None) -> CloudDB:
    """Reason on raw edge facts and write a run database. Returns the open CloudDB.

    origin: the flight start point (default: the first telemetry row's GPS position).
    hfov_deg, image_size: the camera (default: settings.yaml camera).
    The chain's in-memory result is kept on the database as db.chain (ChainResult) and
    db.coverage_intervals, and db.reason_seconds says how long it took."""
    t0 = time.perf_counter()
    s = settings
    tel = sorted(telemetry, key=lambda r: r.time)
    origin = origin or {"lat": tel[0].lat, "lon": tel[0].lon, "label": "flight start point"}
    w, h = image_size or (s["camera"]["width"], s["camera"]["height"])
    cam = CameraModel(int(w), int(h), float(hfov_deg or s["camera"]["hfov_deg"]), s["camera"]["max_range_m"])
    res: ChainResult = run_chain([Batch(sent_time=tel[-1].time, rows=list(edge_rows), telemetry=tel,
                                        alarms=list(edge_alarms))], s, origin, cam)
    coverage = build_coverage(tel, s, origin, cam)

    out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="drone_run_"))
    out.mkdir(parents=True, exist_ok=True)
    db = CloudDB(out / "cloud.db", fresh=True)
    db.bulk_mode()
    db.insert_sightings(res.sightings)
    db.insert_coverage(coverage)
    for a in res.alerts:
        a.id = db.insert_alert(a)
    names = image_names or [""] * len(tel)
    track_rows = []
    for r in tel:
        x, y = gps_to_local(r.lat, r.lon, origin)
        track_rows.append([r.frame_no, r.time.isoformat(), names[r.frame_no] if r.frame_no is not None
                           and r.frame_no < len(names) else "", round(x, 2), round(y, 2), round(r.altitude_m, 2),
                           round(r.heading_deg, 1), r.state])
    (out / "track.json").write_text(json.dumps({
        "columns": ["frame_no", "time", "image_name", "x_m", "y_m", "altitude_m", "heading_deg", "state"],
        "rows": track_rows}), encoding="utf-8")
    by_obj = descriptions_by_object(descriptions or [], res.row_object)
    base_meta = {"data_start": tel[0].time.isoformat(), "data_end": tel[-1].time.isoformat(),
                 "reference_point": origin, "hfov_deg": cam.hfov_deg, "image_size": [cam.width, cam.height],
                 "track_file": "track.json", "edge_rows": len(edge_rows),
                 "descriptions": [d for ds in by_obj.values() for d in ds],
                 "descriptions_unplaced": sum(1 for d in (descriptions or []) if d["row_id"] not in res.row_object)}
    for k, v in {**base_meta, **(meta or {})}.items():
        db.set_meta(k, v)
    db.commit()
    db.chain = res
    db.coverage_intervals = coverage
    db.reason_seconds = time.perf_counter() - t0
    return db
