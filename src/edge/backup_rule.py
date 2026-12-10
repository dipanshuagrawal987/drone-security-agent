"""Edge backup rule: the one safety rule that must work even without internet.

If a person or vehicle is in the restricted zone during the night window,
the edge writes a local alarm IMMEDIATELY (to data/edge_alarms.jsonl - in a
real dock this would also sound a siren / switch on lights) and queues the
alarm for upload. The cloud later stores it as an alert with source = 'edge'.

To avoid spamming one alarm per frame, the edge sends at most one alarm per
object kind (type + colour) per cooldown window.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from src.cloud.georef import row_to_ground
from src.cloud.zones import zone_label, zone_of
from src.config import is_night
from src.models import EdgeAlarm, UploadRow


class BackupRule:
    def __init__(self, settings: dict, alarm_path: Path | None = None):
        self.settings = settings
        self.alarm_path = Path(alarm_path) if alarm_path else None
        self.cooldown_s = float(settings["rules"]["edge_alarm_cooldown_s"])
        self._last: dict[tuple[str, str], datetime] = {}
        self.alarms_written = 0
        if self.alarm_path:
            self.alarm_path.parent.mkdir(parents=True, exist_ok=True)
            self.alarm_path.write_text("", encoding="utf-8")   # fresh file per run

    def check(self, row: UploadRow) -> EdgeAlarm | None:
        if not is_night(row.time, self.settings):
            return None
        pos = row_to_ground(row)
        if pos is None:
            return None
        zone = zone_of(*pos)
        if zone != "restricted":
            return None
        key = (row.object_type, row.colour)
        last = self._last.get(key)
        if last is not None and (row.time - last).total_seconds() < self.cooldown_s:
            return None
        self._last[key] = row.time
        what = row.object_type if row.colour == "unknown" else f"{row.object_type} ({row.colour})"
        alarm = EdgeAlarm(
            time=row.time, frame_no=row.frame_no, object_type=row.object_type,
            colour=row.colour, x_m=round(pos[0], 2), y_m=round(pos[1], 2), zone=zone,
            message=f"Edge alarm: {what} in {zone_label(zone)}, {row.time:%H:%M}.")
        if self.alarm_path:
            # Written straight away, whether or not the internet is up.
            with open(self.alarm_path, "a", encoding="utf-8") as fh:
                fh.write(alarm.model_dump_json() + "\n")
        self.alarms_written += 1
        return alarm
