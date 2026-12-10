"""Human-readable strings must match the assignment's formats exactly."""
from datetime import datetime

from src.cloud import formatting as F
from src.models import Event


def _t(s):
    return datetime.fromisoformat(s)


def test_log_line_brief_format():
    assert F.log_line("Blue truck", "garage", _t("2026-12-10T12:00:00")) == "Blue truck spotted at garage, 12:00."


def test_alert_line_brief_format():
    assert F.msg_person_loiter("main_gate", _t("2026-12-11T00:01:30")) == "Person loitering at main gate, 00:01."


def test_inferred_event_line():
    ev = Event(object_id="car-grey-1", type="IN", zone="driveway", time=_t("2026-12-11T01:47:00"),
               window_start=_t("2026-12-11T00:55:00"), window_end=_t("2026-12-11T01:47:00"), inferred=True)
    assert F.event_line(ev) == "Grey car entered between 00:55 and 01:47 (not observed directly)."


def test_display_names():
    assert F.display_name("truck-blue-1", {"display_names": {}}) == "Blue truck"
    assert F.display_name("truck-blue-1") == "Blue Ford F150"          # override from settings.yaml
    assert F.display_name("car-white-2", {"display_names": {}}) == "White car #2"
    assert F.display_name("person-dark-1", {"display_names": {}}) == "Person (dark clothing)"
    assert F.display_name("van-unknown-1", {"display_names": {}}) == "Van (colour unknown)"


def test_events_report_sorted_one_line_each():
    evs = [Event(object_id="truck-blue-1", type="OUT", zone="main_gate", time=_t("2026-12-10T19:48:00")),
           Event(object_id="truck-blue-1", type="IN", zone="main_gate", time=_t("2026-12-10T19:33:00"))]
    lines = F.events_report(evs, {"display_names": {}})
    assert lines == ["Blue truck entered at main gate, 19:33.", "Blue truck left from main gate, 19:48."]


def test_other_alert_messages():
    t = _t("2026-12-10T22:07:00")
    assert F.msg_repeat_entry("Blue truck", 2, t) == "Blue truck entered 2 times today (latest 22:07)."
    assert F.msg_restricted("Person", t) == "Person in restricted area, 22:07."
    assert F.msg_gate_unwatched(47, _t("2026-12-11T01:00:00"), _t("2026-12-11T01:47:00")) == \
        "Main gate unwatched for 47 min (01:00-01:47)."
