"""Edge backup rule: the one safety rule that must work even without internet.

If a PERSON is seen within `protected_radius_m` of the flight start point
(the stand-in for the drone's dock), the edge writes a local alarm
IMMEDIATELY (to an alarm file; on a real dock this would also sound a siren
or switch on lights) and queues the alarm for upload. The cloud later stores
it as an alert with source = 'edge'.

It uses the same camera maths as the cloud (box bottom-centre + drone pose
-> ground position), on single frames, so it can react within one frame.
This rule replaces the old "anything in the restricted zone at night" rule,
because V2 has no zones (decision approved by the user, see BUILD_LOG).

To avoid one alarm per frame, the edge sends at most one alarm per object
type per cooldown window (edge_alarm_cooldown_s). Colour is not part of the
key: the edge has no object IDs, and a single frame's colour reading flips
(dark / light / unknown), which made one person raise three alarms in 11 s.
While the alarm is on, more people near the start point add nothing new.
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

from src.cloud import formatting as F
from src.cloud.camera import CameraModel
from src.cloud.georef import row_to_ground
from src.models import EdgeAlarm, UploadRow


class BackupRule:
    def __init__(self, settings: dict, origin: dict, cam: CameraModel | None = None,
                 alarm_path: Path | None = None, object_types: tuple[str, ...] = ("person",)):
        self.settings = settings
        self.origin = origin
        self.cam = cam
        self.radius = float(settings["rules"]["protected_radius_m"])
        self.cooldown_s = float(settings["rules"]["edge_alarm_cooldown_s"])
        self.object_types = object_types
        self.alarm_path = Path(alarm_path) if alarm_path else None
        self._last: dict[str, datetime] = {}
        self.alarms_written = 0
        if self.alarm_path:
            self.alarm_path.parent.mkdir(parents=True, exist_ok=True)
            self.alarm_path.write_text("", encoding="utf-8")   # fresh file per run

    def check(self, row: UploadRow) -> EdgeAlarm | None:
        if row.object_type not in self.object_types:
            return None
        pos = row_to_ground(row, self.origin, self.cam)
        if pos is None:
            return None
        dist = math.hypot(*pos)
        if dist > self.radius:
            return None
        key = row.object_type
        last = self._last.get(key)
        if last is not None and (row.time - last).total_seconds() < self.cooldown_s:
            return None
        self._last[key] = row.time
        alarm = EdgeAlarm(time=row.time, frame_no=row.frame_no, object_type=row.object_type,
                          colour=row.colour, x_m=round(pos[0], 2), y_m=round(pos[1], 2),
                          distance_m=round(dist, 1),
                          message=F.msg_edge_alarm(row.object_type, row.colour, dist, row.time))
        if self.alarm_path:
            # Written straight away, whether or not the internet is up.
            with open(self.alarm_path, "a", encoding="utf-8") as fh:
                fh.write(alarm.model_dump_json() + "\n")
        self.alarms_written += 1
        return alarm
