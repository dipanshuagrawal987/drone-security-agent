"""Alert rules: 'alert raised at midnight' and the rest of the rule table."""
from datetime import datetime, timedelta

from src.cloud.coverage import CoverageIndex
from src.cloud.rules import RuleEngine
from src.models import CoverageInterval, EdgeAlarm, Event


def _t(s):
    return datetime.fromisoformat(s)


def _alerts(db, rule_id, object_id="any"):
    return [a for a in db.alerts() if a.rule_id == rule_id
            and (object_id == "any" or a.object_id == object_id)]


def test_alert_raised_at_midnight_person_loitering(db):
    alerts = _alerts(db, "PERSON_LOITER", "person-dark-1")
    assert len(alerts) == 1
    a = alerts[0]
    assert _t("2026-12-10T23:57:00") <= a.t <= _t("2026-12-11T00:10:00")
    assert a.severity == "high"
    assert a.message.startswith("Person loitering at main gate, ")
    assert "stationary" in a.reason and "night window" in a.reason


def test_restricted_area_critical_for_a6(db):
    alerts = _alerts(db, "RESTRICTED_NIGHT", "person-light-1")
    assert len(alerts) == 1 and alerts[0].severity == "critical"
    edge = _alerts(db, "EDGE_BACKUP")
    assert len(edge) == 1 and edge[0].source == "edge" and edge[0].severity == "critical"


def test_repeat_entry_for_blue_truck(db):
    alerts = _alerts(db, "REPEAT_ENTRY", "truck-blue-1")
    assert len(alerts) == 1 and alerts[0].severity == "low"
    assert "entered 2 times today" in alerts[0].message


def test_night_entry_inferred_window_for_grey_car(db, actors):
    alerts = _alerts(db, "NIGHT_ENTRY", "car-grey-1")
    assert len(alerts) == 1
    assert alerts[0].message.startswith("Grey car entered between ")
    assert alerts[0].severity == "high"


def test_gate_unwatched_during_recharge(db, ground_truth):
    dock = [p for p in ground_truth["patrol"] if p["kind"] == "docked"][0]
    alerts = _alerts(db, "GATE_UNWATCHED")
    assert len(alerts) == 1 and alerts[0].severity == "info"
    assert _t(dock["start"]) <= alerts[0].t <= _t(dock["end"]) + timedelta(minutes=2)


def test_no_alerts_for_red_car_or_owner(db):
    ids = {a.object_id for a in db.alerts()}
    assert "car-red-1" not in ids and "car-white-1" not in ids and "car-white-2" not in ids


def _engine(settings, gate_covered=True):
    cov = CoverageIndex()
    if gate_covered:
        cov.append(CoverageInterval(start_t=_t("2026-12-10T00:00:00"), end_t=_t("2026-12-11T23:00:00"),
                                    zones_covered=["main_gate", "outside"], state="hovering"))
    return RuleEngine(settings, cov)


def test_cooldown_prevents_duplicates(settings):
    eng = _engine(settings)
    alarm = lambda t: EdgeAlarm(time=_t(t), frame_no=1, object_type="person", colour="dark",  # noqa
                                x_m=40, y_m=80, zone="restricted", message="Edge alarm")
    assert len(eng.on_edge_alarm(alarm("2026-12-11T00:30:00"))) == 1
    assert len(eng.on_edge_alarm(alarm("2026-12-11T00:35:00"))) == 0     # within 10 min
    assert len(eng.on_edge_alarm(alarm("2026-12-11T00:41:00"))) == 1     # cooldown over
    r = eng.on_confirmed_zone("person-dark-1", _t("2026-12-11T00:30:00"), "restricted", (40, 80))
    r2 = eng.on_confirmed_zone("person-dark-1", _t("2026-12-11T00:30:01"), "restricted", (40, 80))
    assert len(r) == 1 and r2 == []


def test_double_in_when_gate_was_watched(settings):
    eng = _engine(settings, gate_covered=True)
    ev = lambda t: Event(object_id="car-black-1", type="IN", zone="main_gate", time=_t(t))  # noqa
    assert not [a for a in eng.on_event(ev("2026-12-10T14:00:00")) if a.rule_id == "DOUBLE_IN"]
    out = eng.on_event(ev("2026-12-10T14:20:00"))
    assert [a.rule_id for a in out if a.rule_id == "DOUBLE_IN"] == ["DOUBLE_IN"]
    # Without full gate coverage the second IN is just a repeat, not a "double".
    eng2 = _engine(settings, gate_covered=False)
    eng2.on_event(ev("2026-12-10T14:00:00"))
    assert not [a for a in eng2.on_event(ev("2026-12-10T14:20:00")) if a.rule_id == "DOUBLE_IN"]


def test_vehicle_loiter_and_day_person_loiter(settings):
    eng = _engine(settings)
    v = Event(object_id="van-white-1", type="LOITER", zone="main_gate", time=_t("2026-12-10T15:00:00"),
              duration_s=420, detected_at=_t("2026-12-10T15:05:00"))
    out = eng.on_event(v)
    assert out[0].rule_id == "VEHICLE_LOITER" and out[0].severity == "medium"
    assert out[0].message == "White van idling at main gate for 7 min, 15:05."
    p = Event(object_id="person-light-1", type="LOITER", zone="main_gate", time=_t("2026-12-10T15:00:00"),
              duration_s=180, detected_at=_t("2026-12-10T15:02:00"))
    assert eng.on_event(p)[0].severity == "medium"          # daytime -> medium, not high
