"""Alert rules - deterministic Python, no AI involved.

(This module was written with Claude Code from the rule table in the build
spec; see docs/BUILD_LOG.md, "AI usage".)

Every rule is a small function of events, sightings and coverage. All
numbers come from settings.yaml. Each alert carries:
  * message - one line in the assignment's style ("Person loitering at main gate, 00:01.")
  * reason  - the facts and numbers that made the rule fire

Rules
-----
NIGHT_ENTRY       IN event (observed or inferred) in the night window      high
PERSON_LOITER     a person loitering in a watch zone                        high at night, else medium
VEHICLE_LOITER    a vehicle idling at the main gate                         medium
RESTRICTED_NIGHT  anything in the restricted zone at night                  critical
REPEAT_ENTRY      2nd or later IN by the same object on the same day        low
DOUBLE_IN         two INs with no OUT between while the gate was watched    medium
GATE_UNWATCHED    main gate not covered for > N minutes at night            info
EDGE_BACKUP       alarm raised by the edge's offline backup rule            critical

The same (rule, object) cannot fire again within `cooldown_s` (no spam).
"""
from __future__ import annotations

from datetime import datetime, timedelta

from src.cloud import formatting as F
from src.cloud.coverage import CoverageIndex
from src.cloud.zones import zone_label
from src.config import is_night, parse_hhmm
from src.models import Alert, EdgeAlarm, Event, VEHICLE_TYPES


class RuleEngine:
    def __init__(self, settings: dict, coverage: CoverageIndex):
        self.s = settings
        self.coverage = coverage
        self.cooldown = float(settings["rules"]["cooldown_s"])
        self.gate_gap_s = float(settings["rules"]["gate_gap_alert_min"]) * 60.0
        nw = settings["night_window"]
        self.night_text = f"night window {nw['start']}-{nw['end']}"
        self._last_fired: dict[tuple[str, str], datetime] = {}
        self._entries: dict[tuple[str, object], list[datetime]] = {}
        self._last_io: dict[str, Event] = {}
        self._last_gate_t: datetime | None = None
        self.suppressed = 0

    # -- helpers ---------------------------------------------------------------
    def _night(self, t: datetime) -> bool:
        return is_night(t, self.s)

    def _name(self, object_id: str | None) -> str:
        return F.display_name(object_id, self.s)

    def _op_day(self, t: datetime):
        """'Today' for a night patrol: the day starts at 06:00, so 23:50 and
        00:10 belong to the same night."""
        return (t - timedelta(hours=6)).date()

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
        typ = ev.object_id.split("-")[0]

        if ev.type == "IN":
            # NIGHT_ENTRY
            night = self._night(ev.time) or (ev.inferred and ev.window_start is not None
                                              and self._night(ev.window_start))
            if night:
                if ev.inferred:
                    msg = F.msg_night_entry_inferred(name, ev.window_start, ev.window_end)
                    gap_min = round((ev.window_end - ev.window_start).total_seconds() / 60)
                    reason = (f"inferred IN: first seen inside ({zone_label(ev.zone)}) at "
                              f"{ev.window_end:%H:%M:%S}; main gate not watched for {gap_min} min "
                              f"({ev.window_start:%H:%M}-{ev.window_end:%H:%M}); {self.night_text}")
                else:
                    msg = F.msg_night_entry(name, ev.zone, ev.time)
                    reason = (f"observed crossing from outside the property into {zone_label(ev.zone)} at "
                              f"{ev.time:%H:%M:%S}; {self.night_text}")
                out += self._fire("NIGHT_ENTRY", ev.object_id, ev.time, ev.object_id, "high",
                                  msg, reason)

            # REPEAT_ENTRY
            day = self._op_day(ev.time)
            times = self._entries.setdefault((ev.object_id, day), [])
            times.append(ev.time)
            if len(times) >= 2:
                prev = ", ".join(f"{t:%H:%M}" for t in times)
                out += self._fire("REPEAT_ENTRY", ev.object_id, ev.time, ev.object_id, "low",
                                  F.msg_repeat_entry(name, len(times), ev.time),
                                  f"{len(times)} IN events for {ev.object_id} on {day}: {prev}")

            # DOUBLE_IN
            prev_io = self._last_io.get(ev.object_id)
            if prev_io is not None and prev_io.type == "IN":
                if self.coverage.was_covered("main_gate", prev_io.time, ev.time):
                    out += self._fire(
                        "DOUBLE_IN", ev.object_id, ev.time, ev.object_id, "medium",
                        F.msg_double_in(name, ev.time),
                        f"IN at {prev_io.time:%H:%M:%S} and again at {ev.time:%H:%M:%S} with no OUT, "
                        f"while the main gate was watched the whole time -> likely two look-alike vehicles")
            self._last_io[ev.object_id] = ev

        elif ev.type == "OUT":
            self._last_io[ev.object_id] = ev

        elif ev.type == "LOITER":
            t = ev.detected_at or ev.time
            mins = round((ev.duration_s or 0) / 60)
            radius = self.s["events"]["loiter_radius_m"]
            base_reason = (f"stationary {mins} min within {radius} m at {zone_label(ev.zone)} "
                           f"({ev.time:%H:%M}-{t:%H:%M})")
            if typ == "person":
                night = self._night(t)
                out += self._fire("PERSON_LOITER", ev.object_id, t, ev.object_id,
                                  "high" if night else "medium", F.msg_person_loiter(ev.zone, t),
                                  base_reason + (f", {self.night_text}" if night else ", daytime"))
            elif typ in VEHICLE_TYPES and ev.zone == "main_gate":
                out += self._fire("VEHICLE_LOITER", ev.object_id, t, ev.object_id, "medium",
                                  F.msg_vehicle_loiter(name, ev.zone, mins, t), base_reason)
        return out

    # -- rule driven by sightings ---------------------------------------------------
    def on_confirmed_zone(self, object_id: str, t: datetime, zone: str,
                          pos: tuple[float, float]) -> list[Alert]:
        if zone != "restricted" or not self._night(t):
            return []
        return self._fire("RESTRICTED_NIGHT", object_id, t, object_id, "critical",
                          F.msg_restricted(self._name(object_id), t),
                          f"{object_id} confirmed inside restricted area at {t:%H:%M:%S} "
                          f"(position {pos[0]:.1f}, {pos[1]:.1f} m); {self.night_text}")

    # -- rule driven by coverage ----------------------------------------------------
    def on_gate_watched(self, t: datetime) -> list[Alert]:
        """Call for every telemetry row in which the main gate is in view."""
        out = []
        last = self._last_gate_t
        if last is not None:
            gap = (t - last).total_seconds()
            if gap > self.gate_gap_s and (self._night(last) or self._night(t)):
                mins = round(gap / 60)
                out = self._fire("GATE_UNWATCHED", "main_gate", t, None, "info",
                                 F.msg_gate_unwatched(mins, last, t),
                                 f"no camera footprint over the main gate from {last:%H:%M:%S} to "
                                 f"{t:%H:%M:%S} ({mins} min > {self.gate_gap_s / 60:.0f} min limit); "
                                 f"{self.night_text}")
        self._last_gate_t = t
        return out

    def finish(self, end_t: datetime | None) -> list[Alert]:
        """At the end of the data: report a gate gap that is still open."""
        if end_t is None or self._last_gate_t is None:
            return []
        gap = (end_t - self._last_gate_t).total_seconds()
        if gap > self.gate_gap_s:
            saved = self._last_gate_t
            out = self.on_gate_watched(end_t)
            self._last_gate_t = saved
            return out
        return []

    # -- edge alarms ----------------------------------------------------------------
    def on_edge_alarm(self, alarm: EdgeAlarm) -> list[Alert]:
        return self._fire("EDGE_BACKUP", f"edge:{alarm.object_type}-{alarm.colour}", alarm.time,
                          None, "critical", alarm.message,
                          f"edge backup rule: {alarm.object_type} ({alarm.colour}) at "
                          f"({alarm.x_m:.1f}, {alarm.y_m:.1f}) m in {zone_label(alarm.zone)} at "
                          f"{alarm.time:%H:%M:%S}; raised locally on the dock, uploaded after "
                          f"{alarm.queued_seconds:.0f} s", source="edge")


def night_window_text(settings: dict) -> str:
    nw = settings["night_window"]
    return f"{parse_hhmm(nw['start']):%H:%M}-{parse_hhmm(nw['end']):%H:%M}"
