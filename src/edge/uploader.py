"""Edge -> cloud upload queue (simulated, in-process).

A real dock would push data over 4G/Wi-Fi. Here a simple first-in-first-out
queue stands in for that link. While the internet is down (an outage window
given to the edge runner) rows pile up on the edge; when the link comes back, all of
them are sent in one batch, in time order, each tagged with how long it
waited (queued_seconds). Nothing is lost.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime

from src.models import Batch, EdgeAlarm, TelemetryRow, UploadRow


class Uploader:
    def __init__(self, outages: list[tuple[datetime, datetime]] | None = None):
        self.outages = outages or []
        self._rows: deque[UploadRow] = deque()
        self._telemetry: deque[TelemetryRow] = deque()
        self._alarms: deque[EdgeAlarm] = deque()
        self.max_queue_len = 0
        self.rows_queued_total = 0       # rows that had to wait because of an outage
        self.max_delay_s = 0.0

    def connected(self, t: datetime) -> bool:
        return not any(start <= t < end for start, end in self.outages)

    def submit(self, now: datetime, rows: list[UploadRow], telemetry: list[TelemetryRow],
               alarms: list[EdgeAlarm]) -> list[Batch]:
        """Add this second's data. Returns the batches actually sent now (0 or 1)."""
        self._rows.extend(rows)
        self._telemetry.extend(telemetry)
        self._alarms.extend(alarms)
        if not self.connected(now):
            self.rows_queued_total += len(rows)
            self.max_queue_len = max(self.max_queue_len, len(self._rows) + len(self._telemetry))
            return []
        return [self._release(now)]

    def flush(self, now: datetime) -> list[Batch]:
        if self._rows or self._telemetry or self._alarms:
            return [self._release(now)]
        return []

    def _release(self, now: datetime) -> Batch:
        rows = sorted(self._rows, key=lambda r: (r.time, r.row_id))
        tel = sorted(self._telemetry, key=lambda r: r.time)
        alarms = sorted(self._alarms, key=lambda a: a.time)
        for item in (*rows, *tel, *alarms):
            item.queued_seconds = max(0.0, (now - item.time).total_seconds())
            self.max_delay_s = max(self.max_delay_s, item.queued_seconds)
        self._rows.clear()
        self._telemetry.clear()
        self._alarms.clear()
        return Batch(sent_time=now, rows=rows, telemetry=tel, alarms=alarms)
