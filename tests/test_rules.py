"""Alert rules on hand-built events and positions (BUILD_SPEC_V2 4.4): fire when they should, not otherwise."""
from datetime import datetime, timedelta

import pytest

from src.cloud.motion import MotionPoint, MotionResult
from src.cloud.rules import RuleEngine
from src.models import EdgeAlarm, Event

DAY = datetime(2019, 8, 29)
IN_WINDOW = DAY.replace(hour=9, minute=17)       # settings: after_hours 09:15-09:20
OUTSIDE = DAY.replace(hour=9, minute=5)


def ev(oid, kind, t, **kw):
    return Event(object_id=oid, type=kind, time=t, **kw)


def rules(settings):
    return RuleEngine(settings)


def ids(alerts):
    return [a.rule_id for a in alerts]


# -- PERSON_LOITER ------------------------------------------------------------------
def test_person_loiter_medium_outside_window(settings):
    e = ev("person-dark-1", "LOITER", OUTSIDE, duration_s=95, detected_at=OUTSIDE + timedelta(seconds=60),
           details={"distance_m": 18.2})
    out = rules(settings).on_event(e)
    assert ids(out) == ["PERSON_LOITER"] and out[0].severity == "medium"
    assert out[0].t == e.detected_at
    assert out[0].message == "Person (dark clothing) loitering, 09:05 (1 min 35 s, 18 m from the start point)."
    assert "18.2 m" in out[0].reason and "1 min 35 s" in out[0].reason


def test_person_loiter_high_inside_window(settings):
    e = ev("person-light-1", "LOITER", IN_WINDOW, duration_s=70, detected_at=IN_WINDOW + timedelta(seconds=60),
           details={"distance_m": 9})
    out = rules(settings).on_event(e)
    assert out[0].severity == "high" and "demo after-hours window" in out[0].reason


def test_vehicle_loiter_event_is_ignored(settings):
    assert rules(settings).on_event(ev("car-white-1", "LOITER", OUTSIDE, duration_s=300)) == []


# -- VEHICLE_STOPPED_LONG --------------------------------------------------------------
def test_vehicle_stopped_long(settings):
    e = ev("van-white-1", "STOPPED", OUTSIDE, duration_s=130, details={"distance_m": 30, "ended": "moved"})
    out = rules(settings).on_event(e)
    assert ids(out) == ["VEHICLE_STOPPED_LONG"] and out[0].severity == "medium"
    assert out[0].t == OUTSIDE + timedelta(seconds=120)
    assert out[0].message == "White van stopped for 2 min 10 s, 30 m from the start point, since 09:05."


def test_short_vehicle_stop_and_person_stop_do_not_fire(settings):
    r = rules(settings)
    assert r.on_event(ev("van-white-1", "STOPPED", OUTSIDE, duration_s=119)) == []
    assert r.on_event(ev("person-dark-1", "STOPPED", OUTSIDE, duration_s=500)) == []


# -- REPEAT_APPEARANCE / AFTER_HOURS_ACTIVITY ----------------------------------------------
def test_repeat_appearance_counts_visits(settings):
    r = rules(settings)
    first = ev("car-white-1", "APPEARED", OUTSIDE, details={"distance_m": 40, "appearance": 1})
    short = ev("car-white-1", "APPEARED", OUTSIDE + timedelta(seconds=40),
               details={"distance_m": 40, "appearance": 2, "out_of_view_s": 20})
    back = ev("car-white-1", "APPEARED", OUTSIDE + timedelta(seconds=200),
              details={"distance_m": 40, "appearance": 3, "out_of_view_s": 120})
    assert r.on_event(first) == []
    assert r.on_event(short) == []                         # out of view only 20 s < 60 s: same visit
    out = r.on_event(back)
    assert ids(out) == ["REPEAT_APPEARANCE"] and out[0].severity == "low"
    assert out[0].message == "White car seen again, 2nd time today (09:08)."


def test_after_hours_activity(settings):
    r = rules(settings)
    out = r.on_event(ev("bike-unknown-1", "APPEARED", IN_WINDOW, details={"distance_m": 12}))
    assert ids(out) == ["AFTER_HOURS_ACTIVITY"] and out[0].severity == "medium"
    assert "demo after-hours window" in out[0].message + out[0].reason
    assert r.on_event(ev("bike-unknown-2", "APPEARED", OUTSIDE, details={"distance_m": 12})) == []


# -- CLOSE_APPROACH ------------------------------------------------------------------------
def test_close_approach_fires_on_entering_radius(settings):
    r = rules(settings)
    assert r.on_position("person-dark-1", OUTSIDE, 20.0) == []
    out = r.on_position("person-dark-1", OUTSIDE + timedelta(seconds=1), 14.2, 4.0, "S")
    assert ids(out) == ["CLOSE_APPROACH"] and out[0].severity == "high"
    assert "flight start point" in out[0].message and "stand-in for the drone's dock" in out[0].reason
    assert r.on_position("person-dark-1", OUTSIDE + timedelta(seconds=2), 12.0) == []   # still inside


def test_close_approach_vehicle_is_medium_and_cooldown_applies(settings):
    r = rules(settings)
    t = OUTSIDE
    assert r.on_position("car-red-1", t, 10.0)[0].severity == "medium"
    r.on_position("car-red-1", t + timedelta(seconds=5), 30.0)                  # leaves the radius
    assert r.on_position("car-red-1", t + timedelta(seconds=60), 10.0) == []    # back within cooldown
    assert r.suppressed == 1
    r.on_position("car-red-1", t + timedelta(seconds=100), 30.0)
    assert ids(r.on_position("car-red-1", t + timedelta(seconds=700), 10.0)) == ["CLOSE_APPROACH"]


def test_close_approach_never_fires_outside_radius(settings):
    r = rules(settings)
    assert all(r.on_position("truck-blue-1", OUTSIDE + timedelta(seconds=i), 15.5) == [] for i in range(5))


# -- UNWATCHED_GAP ---------------------------------------------------------------------------
def test_unwatched_gap(settings):
    r = rules(settings)
    t = OUTSIDE
    assert r.on_frame(t) == [] and r.on_frame(t + timedelta(seconds=0.2)) == []
    assert r.on_frame(t + timedelta(seconds=10)) == []                         # < 20 s
    out = r.on_frame(t + timedelta(seconds=63))
    assert ids(out) == ["UNWATCHED_GAP"] and out[0].severity == "info"
    assert out[0].message == "No camera frames for 53 s (09:05:10-09:06:03)."


# -- EDGE_BACKUP ---------------------------------------------------------------------------------
def test_edge_alarm_becomes_critical_alert(settings):
    a = EdgeAlarm(time=OUTSIDE, frame_no=5, object_type="person", colour="dark", x_m=3, y_m=-4,
                  distance_m=5.0, message="Edge alarm: person (dark) 5 m from the flight start point, 09:12.",
                  queued_seconds=12)
    out = rules(settings).on_edge_alarm(a)
    assert ids(out) == ["EDGE_BACKUP"] and out[0].severity == "critical" and out[0].source == "edge"


# -- cooldown and the whole-run order ---------------------------------------------------------------
def test_cooldown_per_rule_and_object(settings):
    r = rules(settings)
    e1 = ev("person-dark-1", "LOITER", OUTSIDE, duration_s=70, detected_at=OUTSIDE + timedelta(seconds=60))
    e2 = ev("person-dark-1", "LOITER", OUTSIDE + timedelta(seconds=200), duration_s=70,
            detected_at=OUTSIDE + timedelta(seconds=260))
    e3 = ev("person-dark-2", "LOITER", OUTSIDE + timedelta(seconds=200), duration_s=70,
            detected_at=OUTSIDE + timedelta(seconds=260))
    assert len(r.on_event(e1)) == 1
    assert r.on_event(e2) == []           # same person, within 600 s
    assert len(r.on_event(e3)) == 1       # a different person
    assert r.suppressed == 1


def _pt(t, d):
    return MotionPoint(t, d, 0, d, 0, d, None, None, None, True, 0)


def test_run_orders_by_time_and_resets_close_approach_on_leaving(settings):
    s = dict(settings, rules=dict(settings["rules"], cooldown_s=0))
    res = MotionResult("person-dark-1")
    res.points = [_pt(OUTSIDE, 12), _pt(OUTSIDE + timedelta(seconds=1), 11)]
    res.events = [ev("person-dark-1", "APPEARED", OUTSIDE, detected_at=OUTSIDE, details={"distance_m": 12}),
                  ev("person-dark-1", "LEFT_VIEW", OUTSIDE + timedelta(seconds=1))]
    later = OUTSIDE + timedelta(seconds=30)
    res.points += [_pt(later, 10)]
    res.events += [ev("person-dark-1", "APPEARED", later, detected_at=later,
                      details={"distance_m": 10, "out_of_view_s": 29})]
    alerts = RuleEngine(s).run({"person-dark-1": res}, frame_times=[OUTSIDE, later])
    # same time -> sorted by rule name
    assert [a.rule_id for a in alerts] == ["CLOSE_APPROACH", "CLOSE_APPROACH", "UNWATCHED_GAP"]
    assert alerts == sorted(alerts, key=lambda a: a.t)
