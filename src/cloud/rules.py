"""Alert rules: deterministic Python, no AI involved (BUILD_SPEC_V2 Section 4.4).

There are no zones and no gate. Rules use the movement events from
src/cloud/motion.py, the distance to the flight start point, and the frame
times. All numbers come from settings.yaml (rules, motion, after_hours).

rule_id               Fires when                                                     Severity
PERSON_LOITER         a LOITER event (a person stopped >= loiter_min_s)              high inside the demo
                                                                                     after-hours window, else medium
VEHICLE_STOPPED_LONG  a vehicle STOPPED for >= vehicle_stop_alert_s                   medium
CLOSE_APPROACH        an object comes within protected_radius_m of the flight         high (person),
                      start point (a stand-in for the drone's dock)                  medium (vehicle)
REPEAT_APPEARANCE     the same object ID APPEARS again after >= repeat_gap_s out of view   low
AFTER_HOURS_ACTIVITY  an APPEARED event inside the demo after-hours window            medium
UNWATCHED_GAP         no camera frames for >= gap_alert_s                             info
EDGE_BACKUP           alarm raised offline by the edge's backup rule                  critical

Each alert has a one-line `message` in the brief's style and a `reason` with
the numbers (distance, speed, duration, times). The same (rule, object)
cannot fire again within cooldown_s, so one parked car cannot flood the list.

Alerts are timed when the system could first know (e.g. a loiter alert at
"stopped + 60 s", not at the start of the stop), and `run()` processes
everything in that order so the cooldown behaves as it would live.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Iterable

from src.cloud import formatting as F
from src.cloud.motion import MotionResult
from src.config import after_hours_text, in_after_hours
from src.models import Alert, EdgeAlarm, Event, VEHICLE_TYPES

DOCK_NOTE = "flight start point (stand-in for the drone's dock)"


class RuleEngine:
    def __init__(self, settings: dict):
        r = settings["rules"]
        self.s = settings
        self.cooldown = float(r["cooldown_s"])
        self.stop_alert_s = float(r["vehicle_stop_alert_s"])
        self.radius = float(r["protected_radius_m"])
        self.repeat_gap = float(r["repeat_gap_s"])
        self.gap_alert = float(r["gap_alert_s"])
        self.loiter_min = float(settings["motion"]["loiter_min_s"])
        self._last_fired: dict[tuple[str, str], datetime] = {}
        self._visits: dict[tuple[str, object], int] = {}
        self._inside: dict[str, bool] = {}
        self._last_frame: datetime | None = None
        self.suppressed = 0

    # -- helpers ---------------------------------------------------------------
    def _name(self, object_id: str | None) -> str:
        return F.display_name(object_id, self.s)

    def _fire(self, rule_id: str, key: str | None, t: datetime, object_id: str | None,
              severity: str, message: str, reason: str, source: str = "cloud") -> list[Alert]:
        ck = (rule_id, key or "")
        last = self._last_fired.get(ck)
        if last is not None and abs((t - last).total_seconds()) < self.cooldown:
            self.suppressed += 1
            return []
        self._last_fired[ck] = t
        return [Alert(t=t, object_id=object_id, rule_id=rule_id, severity=severity,
                      message=message, reason=reason, source=source)]

    # -- rules driven by events ----------------------------------------------------
    def on_event(self, ev: Event) -> list[Alert]:
        out: list[Alert] = []
        name = self._name(ev.object_id)
        typ = F.object_type_of(ev.object_id)
        d = ev.details or {}
        dist = d.get("distance_m")

        if ev.type == "LOITER" and typ == "person":
            t = ev.detected_at or ev.time
            late = in_after_hours(t, self.s)
            seconds = ev.duration_s if ev.duration_s is not None else self.loiter_min
            reason = (f"stood still (within {self.s['motion']['stop_radius_m']} m) from {ev.time:%H:%M:%S}"
                      f" for {F.duration_text(seconds)} (loiter limit {F.duration_text(self.loiter_min)}),"
                      f" {dist} m from the flight start point")
            reason += f"; inside the {after_hours_text(self.s)}" if late else "; outside the demo after-hours window"
            if ev.inferred:
                reason += "; part of the stop was not watched"
            out += self._fire("PERSON_LOITER", ev.object_id, t, ev.object_id, "high" if late else "medium",
                              F.msg_person_loiter(name, ev.time, seconds, dist or 0), reason)

        elif ev.type == "STOPPED" and typ in VEHICLE_TYPES and (ev.duration_s or 0) >= self.stop_alert_s:
            t = ev.time + timedelta(seconds=self.stop_alert_s)
            reason = (f"stopped (moved less than {self.s['motion']['stop_radius_m']} m) from {ev.time:%H:%M:%S}"
                      f" for {F.duration_text(ev.duration_s)} (limit {F.duration_text(self.stop_alert_s)}),"
                      f" {dist} m from the flight start point; ended: {d.get('ended', 'unknown')}")
            if ev.inferred:
                reason += "; part of the stop was not watched"
            out += self._fire("VEHICLE_STOPPED_LONG", ev.object_id, t, ev.object_id, "medium",
                              F.msg_vehicle_stopped(name, ev.time, ev.duration_s, dist or 0), reason)

        elif ev.type == "APPEARED":
            day = ev.time.date()
            gap = d.get("out_of_view_s")
            key = (ev.object_id, day)
            if gap is None or gap >= self.repeat_gap:
                self._visits[key] = self._visits.get(key, 0) + 1
                n = self._visits[key]
                if n >= 2:
                    out += self._fire("REPEAT_APPEARANCE", ev.object_id, ev.time, ev.object_id, "low",
                                      F.msg_repeat_appearance(name, n, ev.time),
                                      f"appeared at {ev.time:%H:%M:%S} after {F.duration_text(gap)} out of view"
                                      f" (limit {F.duration_text(self.repeat_gap)}); visit number {n} on {day}")
            if in_after_hours(ev.time, self.s):
                out += self._fire("AFTER_HOURS_ACTIVITY", ev.object_id, ev.time, ev.object_id, "medium",
                                  F.msg_after_hours(name, ev.time),
                                  f"appeared at {ev.time:%H:%M:%S}, {dist} m from the flight start point;"
                                  f" inside the {after_hours_text(self.s)} (real footage was filmed in daytime)")
        return out

    # -- rule driven by positions ---------------------------------------------------
    def on_position(self, object_id: str, t: datetime, distance_m: float,
                    speed_kmh: float | None = None, direction: str | None = None) -> list[Alert]:
        """CLOSE_APPROACH: fires when the object comes inside the protected radius."""
        inside = distance_m <= self.radius
        was = self._inside.get(object_id, False)
        self._inside[object_id] = inside
        if not inside or was:
            return []
        typ = F.object_type_of(object_id)
        how = ""
        if speed_kmh is not None:
            how = f", moving {direction + ' ' if direction else ''}at {speed_kmh:.0f} km/h"
        return self._fire("CLOSE_APPROACH", object_id, t, object_id, "high" if typ == "person" else "medium",
                          F.msg_close_approach(self._name(object_id), t, distance_m, self.radius),
                          f"{distance_m:.1f} m from the {DOCK_NOTE} at {t:%H:%M:%S}"
                          f" (protected radius {self.radius:.0f} m){how}")

    def on_object_left(self, object_id: str) -> None:
        """Called at LEFT_VIEW: the next sighting inside the radius counts as a new approach."""
        self._inside[object_id] = False

    # -- rule driven by frames ---------------------------------------------------------
    def on_frame(self, t: datetime) -> list[Alert]:
        """Call once per camera frame, in time order (UNWATCHED_GAP)."""
        out: list[Alert] = []
        last = self._last_frame
        if last is not None:
            gap = (t - last).total_seconds()
            if gap >= self.gap_alert:
                out = self._fire("UNWATCHED_GAP", f"gap@{last.isoformat()}", t, None, "info",
                                 F.msg_unwatched_gap(gap, last, t),
                                 f"no camera frames from {last:%H:%M:%S} to {t:%H:%M:%S}"
                                 f" ({F.duration_text(gap)}, limit {F.duration_text(self.gap_alert)});"
                                 f" anything that happened then was not seen")
        self._last_frame = t
        return out

    # -- edge alarms ----------------------------------------------------------------
    def on_edge_alarm(self, alarm: EdgeAlarm) -> list[Alert]:
        return self._fire("EDGE_BACKUP", f"edge:{alarm.object_type}-{alarm.colour}", alarm.time,
                          None, "critical", alarm.message,
                          f"edge backup rule: {alarm.object_type} ({alarm.colour}) {alarm.distance_m:.1f} m"
                          f" from the {DOCK_NOTE} at {alarm.time:%H:%M:%S} (position {alarm.x_m:.1f},"
                          f" {alarm.y_m:.1f} m); raised locally on the drone, uploaded after"
                          f" {alarm.queued_seconds:.0f} s", source="edge")

    # -- everything, in the order it would happen live ------------------------------
    def run(self, results: dict[str, MotionResult], frame_times: Iterable[datetime] = (),
            edge_alarms: Iterable[EdgeAlarm] = ()) -> list[Alert]:
        """Evaluate all rules over a whole run. Returns alerts sorted by time."""
        items: list[tuple[datetime, int, object]] = []
        for t in frame_times:
            items.append((t, 0, ("frame", t)))
        for oid, res in results.items():
            for p in res.points:
                items.append((p.t, 1, ("pos", oid, p)))
            for ev in res.events:
                if ev.type == "LEFT_VIEW":
                    items.append((ev.time, 3, ("left", oid)))
                else:
                    when = ev.detected_at or ev.time
                    if ev.type == "STOPPED" and (ev.duration_s or 0) >= self.stop_alert_s:
                        when = ev.time + timedelta(seconds=self.stop_alert_s)
                    items.append((when, 2, ("event", ev)))
        for a in edge_alarms:
            items.append((a.time, 2, ("edge", a)))
        items.sort(key=lambda it: (it[0], it[1]))
        out: list[Alert] = []
        for _, _, item in items:
            kind = item[0]
            if kind == "frame":
                out += self.on_frame(item[1])
            elif kind == "pos":
                p = item[2]
                out += self.on_position(item[1], p.t, p.distance_m, p.speed_kmh, p.direction)
            elif kind == "event":
                out += self.on_event(item[1])
            elif kind == "left":
                self.on_object_left(item[1])
            elif kind == "edge":
                out += self.on_edge_alarm(item[1])
        return sorted(out, key=lambda a: (a.t, a.rule_id))
