"""SQLite storage for the cloud module.

Only three main tables are stored (plus a tiny key/value `meta` table):
  * sightings - object ID, time, ground position (one row per object per frame)
  * coverage  - what the drone was watching, and when
  * alerts    - alert history
Movement events, first/last seen and frame descriptions are all recomputed
from these on demand (src/cloud/derived.py), so there is a single source of
truth. One database per run: data/runs/<session>/<stage>/cloud.db.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from src.config import get_settings
from src.models import Alert, CoverageInterval, Sighting

SCHEMA = """
-- Main log: one row per object per frame it was seen in.
CREATE TABLE IF NOT EXISTS sightings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id  TEXT    NOT NULL,      -- e.g. 'truck-blue-1' (type + colour encoded)
    t          TEXT    NOT NULL,      -- ISO timestamp
    x_m        REAL    NOT NULL,      -- ground position, metres
    y_m        REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sightings_obj_t ON sightings(object_id, t);
CREATE INDEX IF NOT EXISTS idx_sightings_t     ON sightings(t);

-- What the camera was watching, and when (built from telemetry).
CREATE TABLE IF NOT EXISTS coverage (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    start_t       TEXT NOT NULL,
    end_t         TEXT NOT NULL,
    footprint_wkt TEXT NOT NULL,      -- ground patch in view: polygon, metres from the flight start point
    centre_x_m    REAL NOT NULL,      -- its centre (east of the start point)
    centre_y_m    REAL NOT NULL,      -- (north of the start point)
    state         TEXT NOT NULL       -- hovering | flying
);
CREATE INDEX IF NOT EXISTS idx_coverage_t ON coverage(start_t, end_t);

-- Alert history (fixed record for the dashboard).
CREATE TABLE IF NOT EXISTS alerts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    t              TEXT NOT NULL,      -- when the alert condition was met (or window end if inferred)
    object_id      TEXT,
    rule_id        TEXT NOT NULL,
    severity       TEXT NOT NULL,      -- info | low | medium | high | critical
    message        TEXT NOT NULL,      -- brief-style line, e.g. 'Person loitering, 09:21 (3 min, 18 m from the start point).'
    reason         TEXT NOT NULL,      -- why the rule fired, with numbers
    source         TEXT NOT NULL DEFAULT 'cloud',  -- cloud | edge
    recommendation TEXT                -- filled by the investigator agent (nullable)
);
CREATE INDEX IF NOT EXISTS idx_alerts_t ON alerts(t);

-- Small metadata table (session, stage, flight start point, camera, run report).
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


def _ts(t: datetime | str | None) -> str | None:
    if t is None:
        return None
    return t if isinstance(t, str) else t.isoformat()


class CloudDB:
    """Thin wrapper around one SQLite file."""

    def __init__(self, path: str | Path, fresh: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        must_clear = False
        if fresh and self.path.exists():
            try:
                self.path.unlink()
            except PermissionError:       # Windows: file still open elsewhere -> empty it instead
                must_clear = True
        # check_same_thread=False: Streamlit may call from different threads.
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._lock = threading.Lock()
        if must_clear:
            self.conn.executescript("DROP TABLE IF EXISTS sightings; DROP TABLE IF EXISTS coverage; "
                                    "DROP TABLE IF EXISTS alerts; DROP TABLE IF EXISTS meta;")
        self.conn.executescript(SCHEMA)
        self.version = 0          # bumped on every write; used to invalidate caches

    # -- settings ----------------------------------------------------------
    @property
    def settings(self) -> dict:
        """Project settings plus any overrides stored with this database."""
        return get_settings(self.get_meta("settings_overrides") or {})

    def bulk_mode(self) -> None:
        """Faster writes while the pipeline fills a fresh database."""
        self.conn.execute("PRAGMA synchronous=OFF")
        self.conn.execute("PRAGMA journal_mode=MEMORY")

    def commit(self) -> None:
        with self._lock:
            self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # -- generic -------------------------------------------------------------
    def query(self, sql: str, params: Iterable[Any] = ()) -> list[tuple]:
        with self._lock:
            return self.conn.execute(sql, tuple(params)).fetchall()

    def set_meta(self, key: str, value: Any) -> None:
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                              (key, json.dumps(value, default=str)))
        self.version += 1

    def get_meta(self, key: str, default: Any = None) -> Any:
        rows = self.query("SELECT value FROM meta WHERE key = ?", (key,))
        return json.loads(rows[0][0]) if rows else default

    def all_meta(self) -> dict:
        return {k: json.loads(v) for k, v in self.query("SELECT key, value FROM meta")}

    # -- sightings -----------------------------------------------------------
    def insert_sightings(self, rows: list[Sighting]) -> None:
        if not rows:
            return
        with self._lock:
            self.conn.executemany(
                "INSERT INTO sightings(object_id, t, x_m, y_m) VALUES (?, ?, ?, ?)",
                [(s.object_id, s.t.isoformat(), round(s.x_m, 3), round(s.y_m, 3)) for s in rows])
        self.version += 1

    def sightings(self, object_id: str | None = None, start: datetime | None = None,
                  end: datetime | None = None, id_prefix: str | None = None) -> list[Sighting]:
        sql, params = "SELECT object_id, t, x_m, y_m FROM sightings WHERE 1=1", []
        if object_id:
            sql += " AND object_id = ?"
            params.append(object_id)
        if id_prefix:
            sql += " AND object_id LIKE ?"
            params.append(id_prefix + "%")
        if start:
            sql += " AND t >= ?"
            params.append(_ts(start))
        if end:
            sql += " AND t <= ?"
            params.append(_ts(end))
        sql += " ORDER BY t, id"
        return [Sighting(object_id=o, t=datetime.fromisoformat(t), x_m=x, y_m=y)
                for o, t, x, y in self.query(sql, params)]

    def object_ids(self) -> list[str]:
        return [r[0] for r in self.query("SELECT DISTINCT object_id FROM sightings ORDER BY object_id")]

    # -- coverage ------------------------------------------------------------
    def insert_coverage(self, intervals: list[CoverageInterval]) -> None:
        if not intervals:
            return
        with self._lock:
            self.conn.executemany(
                "INSERT INTO coverage(start_t, end_t, footprint_wkt, centre_x_m, centre_y_m, state) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(c.start_t.isoformat(), c.end_t.isoformat(), c.footprint_wkt, c.centre_x_m, c.centre_y_m,
                  c.state) for c in intervals])
        self.version += 1

    def coverage(self) -> list[CoverageInterval]:
        return [CoverageInterval(start_t=datetime.fromisoformat(s), end_t=datetime.fromisoformat(e),
                                 footprint_wkt=w, centre_x_m=cx, centre_y_m=cy, state=st)
                for s, e, w, cx, cy, st in self.query(
                    "SELECT start_t, end_t, footprint_wkt, centre_x_m, centre_y_m, state FROM coverage "
                    "ORDER BY start_t")]

    # -- alerts --------------------------------------------------------------
    def insert_alert(self, a: Alert) -> int:
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO alerts(t, object_id, rule_id, severity, message, reason, source, "
                "recommendation) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (a.t.isoformat(), a.object_id, a.rule_id, a.severity, a.message, a.reason,
                 a.source, a.recommendation))
        self.version += 1
        return int(cur.lastrowid)

    def set_recommendation(self, alert_id: int, text: str) -> None:
        with self._lock:
            self.conn.execute("UPDATE alerts SET recommendation = ? WHERE id = ?", (text, alert_id))
            self.conn.commit()
        self.version += 1

    def alerts(self, severity: str | list[str] | None = None, start: datetime | None = None,
               end: datetime | None = None) -> list[Alert]:
        sql, params = ("SELECT id, t, object_id, rule_id, severity, message, reason, source, "
                       "recommendation FROM alerts WHERE 1=1", [])
        if severity:
            sev = [severity] if isinstance(severity, str) else list(severity)
            sql += f" AND severity IN ({','.join('?' * len(sev))})"
            params += sev
        if start:
            sql += " AND t >= ?"
            params.append(_ts(start))
        if end:
            sql += " AND t <= ?"
            params.append(_ts(end))
        sql += " ORDER BY t, id"
        return [Alert(id=i, t=datetime.fromisoformat(t), object_id=o, rule_id=r, severity=s,
                      message=m, reason=re_, source=src, recommendation=rec)
                for i, t, o, r, s, m, re_, src, rec in self.query(sql, params)]
