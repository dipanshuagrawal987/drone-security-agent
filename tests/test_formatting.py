"""Human-readable lines must match the brief-style formats of BUILD_SPEC_V2 4.4."""
from datetime import datetime

from src.cloud import formatting as F
from src.models import Event

NO_NAMES = {"display_names": {}}


def _t(s):
    return datetime.fromisoformat(s)


def test_spec_examples():
    cases = [
        (Event(object_id="car-white-1", type="APPEARED", time=_t("2019-08-29T09:14:05"),
               details={"distance_m": 42.3}),
         "White car appeared, 09:14:05, 42 m from the start point."),
        (Event(object_id="car-white-1", type="LEFT_VIEW", time=_t("2019-08-29T09:15:20")),
         "White car left the camera view, 09:15:20."),
        (Event(object_id="car-white-1", type="APPROACHING", time=_t("2019-08-29T09:14:10"),
               details={"direction": "NE", "speed_kmh": 28, "distance_m": 30}),
         "White car coming towards the start point, heading NE at 28 km/h, 09:14:10."),
        (Event(object_id="truck-unknown-1", type="MOVING_AWAY", time=_t("2019-08-29T09:16:02"),
               details={"direction": "SW", "speed_kmh": 35}),
         "Truck (colour unknown) moving away from the start point, heading SW at 35 km/h, 09:16:02."),
        (Event(object_id="van-white-1", type="STOPPED", time=_t("2019-08-29T09:18:00"), duration_s=130),
         "White van stopped for 2 min 10 s, 09:18:00."),
        (Event(object_id="person-unknown-1", type="LOITER", time=_t("2019-08-29T09:21:40"), duration_s=185,
               details={"distance_m": 18.4}),
         "Person loitering, 09:21 (3 min 5 s, 18 m from the start point)."),
    ]
    for ev, expected in cases:
        assert F.event_line(ev, NO_NAMES) == expected


def test_inferred_lines_are_marked():
    ev = Event(object_id="car-grey-1", type="APPROACHING", time=_t("2019-08-29T09:15:40"), inferred=True,
               window_start=_t("2019-08-29T09:14:47"), window_end=_t("2019-08-29T09:15:40"),
               details={"distance_m": 20.2, "from_distance_m": 61})
    assert F.event_line(ev, NO_NAMES) == ("Grey car came closer to the start point between 09:14 and 09:15 "
                                          "(61 m -> 20 m) (not observed directly).")
    stop = Event(object_id="car-grey-1", type="STOPPED", time=_t("2019-08-29T09:16:00"), duration_s=75,
                 inferred=True)
    assert F.event_line(stop, NO_NAMES).endswith("(not observed directly).")


def test_display_names():
    assert F.display_name("truck-blue-1", NO_NAMES) == "Blue truck"
    assert F.display_name("truck-blue-1", {"display_names": {"truck-blue-1": "Delivery truck"}}) == "Delivery truck"
    assert F.display_name("car-white-2", NO_NAMES) == "White car #2"
    assert F.display_name("person-dark-1", NO_NAMES) == "Person (dark clothing)"
    assert F.display_name("van-unknown-1", NO_NAMES) == "Van (colour unknown)"


def test_events_report_sorted_one_line_each():
    evs = [Event(object_id="truck-blue-1", type="LEFT_VIEW", time=_t("2019-08-29T09:18:00")),
           Event(object_id="truck-blue-1", type="APPEARED", time=_t("2019-08-29T09:17:00"),
                 details={"distance_m": 50})]
    assert F.events_report(evs, NO_NAMES) == ["Blue truck appeared, 09:17:00, 50 m from the start point.",
                                              "Blue truck left the camera view, 09:18:00."]
    assert F.events_report(evs, NO_NAMES, newest_first=True)[0].startswith("Blue truck left")


def test_durations_and_ordinals():
    assert F.duration_text(45) == "45 s"
    assert F.duration_text(120) == "2 min"
    assert F.duration_text(130) == "2 min 10 s"
    t = _t("2019-08-29T09:30:00")
    assert F.msg_repeat_appearance("White car", 2, t) == "White car seen again, 2nd time today (09:30)."
    assert F.msg_repeat_appearance("White car", 3, t) == "White car seen again, 3rd time today (09:30)."
    assert F.msg_repeat_appearance("White car", 11, t) == "White car seen again, 11th time today (09:30)."


def test_alert_messages():
    t = _t("2019-08-29T09:14:05")
    assert F.msg_close_approach("Person", t, 9.6, 15) == \
        "Person within 10 m of the flight start point (protected radius 15 m), 09:14:05."
    assert F.msg_unwatched_gap(53, t, _t("2019-08-29T09:14:58")) == "No camera frames for 53 s (09:14:05-09:14:58)."
    assert F.msg_edge_alarm("person", "dark", 9.6, t) == "Edge alarm: person (dark) 10 m from the flight start point, 09:14."
    assert "zone" not in F.msg_after_hours("Person", t) and "gate" not in F.msg_after_hours("Person", t)
