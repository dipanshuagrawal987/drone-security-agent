"""Cloud pipeline: upload batches in, sightings / coverage / alerts out.

process_batch(batch) does, in order:
  1. telemetry  -> coverage intervals (+ the gate-unwatched rule) + drone track
  2. rows       -> ground position (camera maths) -> object IDs (grouping)
                -> `sightings` table -> events (live) -> alert rules
  3. edge alarms -> EDGE_BACKUP alerts
Late batches (released after an outage) are simply sorted by time first, so
the result is exactly the same as if the link had never gone down.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src.cloud.coverage import CoverageBuilder
from src.cloud.db import CloudDB
from src.cloud.events import EventEngine
from src.cloud.georef import gps_to_local, row_to_ground
from src.cloud.grouping import Grouper
from src.cloud.rules import RuleEngine
from src.config import DATA_DIR, ROOT, anchor_time, get_settings
from src.models import Alert, Batch

STATE_CODES = {"hovering": 0, "flying": 1, "docked": 2}


class CloudPipeline:
    def __init__(self, db: CloudDB, settings: dict | None = None, track_path: Path | None = None,
                 confirm_n: int | None = None):
        self.db = db
        self.s = settings or db.settings
        self.track_path = Path(track_path) if track_path else None
        self.grouper = Grouper(self.s, confirm_n=confirm_n)
        self.coverage = CoverageBuilder(self.s)
        self.events: EventEngine | None = None          # created at the first data point
        self.rules = RuleEngine(self.s, self.coverage.index)
        self.track: list[list] = []
        self.data_start: datetime | None = None
        self.data_end: datetime | None = None
        self.stats = defaultdict(float)
        self.new_alerts: list[Alert] = []
        self._t0 = time.time()

    def _start(self, t: datetime) -> None:
        if self.data_start is None:
            self.data_start = t
            self.db.set_meta("data_start", t.isoformat())
            self.events = EventEngine(self.s, self.coverage.index, t)

    def _store_alerts(self, alerts: list[Alert]) -> None:
        for a in alerts:                         # written immediately
            a.id = self.db.insert_alert(a)
            self.new_alerts.append(a)
            self.stats["alerts"] += 1

    def process_batch(self, batch: Batch) -> list[Alert]:
        before = len(self.new_alerts)
        self.stats["batches"] += 1
        # 1. Telemetry -> coverage, gate rule, drone track.
        for tel in sorted(batch.telemetry, key=lambda r: r.time):
            self._start(tel.time)
            self.data_end = max(self.data_end or tel.time, tel.time)
            zones = self.coverage.add(tel)
            if "main_gate" in zones:
                self._store_alerts(self.rules.on_gate_watched(tel.time))
            x, y = gps_to_local(tel.lat, tel.lon)
            self.track.append([tel.frame_no, tel.time.isoformat(), round(x, 2), round(y, 2),
                               round(tel.heading_deg, 1), STATE_CODES.get(tel.state, 0),
                               tel.location_label])
            self.stats["max_upload_delay_s"] = max(self.stats["max_upload_delay_s"], tel.queued_seconds)
        self.db.insert_coverage(self.coverage.take_closed())

        # 2. Detections -> sightings -> events -> rules (grouped per frame time).
        by_time: dict[datetime, list] = defaultdict(list)
        for row in sorted(batch.rows, key=lambda r: (r.time, r.row_id)):
            self.stats["rows_received"] += 1
            self.stats["max_upload_delay_s"] = max(self.stats["max_upload_delay_s"], row.queued_seconds)
            pos = row_to_ground(row)
            if pos is None:
                self.stats["rows_dropped"] += 1
                continue
            by_time[row.time].append((row.object_type, row.colour, pos[0], pos[1]))
        for t in sorted(by_time):
            self._start(t)
            sightings = self.grouper.process_frame(t, by_time[t])
            self.db.insert_sightings(sightings)
            self.stats["sightings"] += len(sightings)
            for s in sightings:
                for ev in self.events.add(s):
                    self.stats["events"] += 1
                    self._store_alerts(self.rules.on_event(ev))
                tr = self.events.trackers[s.object_id]
                self._store_alerts(self.rules.on_confirmed_zone(
                    s.object_id, s.t, tr.confirmed_zone, (s.x_m, s.y_m)))

        # 3. Edge alarms.
        for alarm in batch.alarms:
            self._store_alerts(self.rules.on_edge_alarm(alarm))
            self.stats["edge_alarms"] += 1
        if int(self.stats["batches"]) % 500 == 0:
            self.db.commit()
        return self.new_alerts[before:]

    def finish(self, scenario_name: str | None = None) -> dict:
        self.db.insert_coverage(self.coverage.finish())
        self._store_alerts(self.rules.finish(self.data_end))
        g = self.grouper.stats
        report = {
            "scenario": scenario_name,
            "data_start": self.data_start.isoformat() if self.data_start else None,
            "data_end": self.data_end.isoformat() if self.data_end else None,
            "rows_received": int(self.stats["rows_received"]),
            "rows_dropped": int(self.stats["rows_dropped"]),
            "sightings": int(self.stats["sightings"]),
            "objects": len(self.events.trackers) if self.events else 0,
            "events": int(self.stats["events"]),
            "alerts": int(self.stats["alerts"]),
            "edge_alarms": int(self.stats["edge_alarms"]),
            "colour_flips_fixed": g["colour_fixed"],
            "noise_detections_dropped": g["noise_dropped"],
            "max_upload_delay_s": round(self.stats["max_upload_delay_s"], 1),
            "processing_s": round(time.time() - self._t0, 2),
            "telemetry_rows": len(self.track),
        }
        for k, v in report.items():
            self.db.set_meta(k, v)
        self.db.set_meta("dropped_rows", report["rows_dropped"])
        if self.data_end:
            self.db.set_meta("data_end", self.data_end.isoformat())
        if self.track_path:
            self.track_path.parent.mkdir(parents=True, exist_ok=True)
            self.track_path.write_text(json.dumps({"columns": ["frame_no", "time", "x", "y",
                                                               "heading", "state", "zone"],
                                                   "rows": self.track}), encoding="utf-8")
            try:
                rel = self.track_path.resolve().relative_to(ROOT)
                self.db.set_meta("drone_track_path", rel.as_posix())
            except ValueError:
                self.db.set_meta("drone_track_path", str(self.track_path.resolve()))
        self.db.commit()
        return report


# ---------------------------------------------------------------------------
# Convenience runners
# ---------------------------------------------------------------------------

def default_outages(settings: dict) -> list[tuple[datetime, datetime]]:
    o = settings["scenario"]["outage"]
    return [(anchor_time(o["start"], settings), anchor_time(o["end"], settings))]


def run_scenario_pipeline(scenario_dir: Path, db_path: Path | None = None,
                          track_path: Path | None = None, alarm_path: Path | None = None,
                          outages: list | None = None, settings: dict | None = None,
                          edge_stats=None) -> tuple[CloudDB, dict]:
    """Edge -> uploader -> cloud for a generated scenario folder."""
    from src.edge.edge_runner import EdgeStats, run_edge

    s = settings or get_settings()
    scenario_dir = Path(scenario_dir)
    db = CloudDB(db_path or DATA_DIR / "cloud.db", fresh=True)
    db.bulk_mode()
    db.set_meta("scenario", scenario_dir.name)
    db.set_meta("sim_fps", s["scenario"]["sim_fps"])
    db.set_meta("mode", "camera")
    pipe = CloudPipeline(db, s, track_path or DATA_DIR / scenario_dir.name / "drone_track.json")
    stats = edge_stats if edge_stats is not None else EdgeStats()
    for batch in run_edge(scenario_dir / "frames.jsonl", s,
                          outages=default_outages(s) if outages is None else outages,
                          alarm_path=alarm_path, stats=stats):
        pipe.process_batch(batch)
    report = pipe.finish(scenario_dir.name)
    report["edge"] = {k: (round(v, 1) if isinstance(v, float) else v)
                      for k, v in vars(stats).items()}
    db.set_meta("edge_stats", report["edge"])
    db.commit()
    return db, report


def run_text_pipeline(text: str, db_path: Path, frame_interval_s: float | None = None
                      ) -> tuple[CloudDB, dict, list[str]]:
    """Typed frames -> edge (text parser) -> cloud, in a SEPARATE database."""
    from src.edge.edge_runner import run_edge
    from src.edge.text_parser import parse_text_frames

    base = get_settings()
    tm = base["text_mode"]
    overrides = {"events": {"zone_confirm_n": tm["zone_confirm_n"]},
                 "grouping": {"track_confirm_n": tm["track_confirm_n"]},
                 # A typed "Time 00:01, location: gate" means the drone stays there
                 # until the next Time line, so coverage carries over between lines.
                 "coverage": {"max_row_gap_s": 3600},
                 # The demo's friendly names (e.g. "Blue Ford F150") do not apply here.
                 "display_names": None}
    s = get_settings(overrides)
    frames, warnings = parse_text_frames(text, frame_interval_s=frame_interval_s)
    db = CloudDB(db_path, fresh=True)
    db.set_meta("settings_overrides", overrides)
    db.set_meta("mode", "text")
    db.set_meta("scenario", "typed input")
    pipe = CloudPipeline(db, s, track_path=Path(db_path).with_suffix(".track.json"))
    for batch in run_edge(frames, s, outages=[], alarm_path=Path(db_path).with_suffix(".alarms.jsonl")):
        pipe.process_batch(batch)
    report = pipe.finish("typed input")
    return db, report, warnings
