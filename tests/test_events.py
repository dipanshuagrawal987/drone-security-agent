"""Events: 'truck logged correctly', IN/OUT direction, inferred windows, no flicker."""
from datetime import datetime, timedelta

from src.cloud.coverage import CoverageIndex
from src.cloud.events import EventTracker, derive_events
from src.models import Sighting


def _t(s):
    return datetime.fromisoformat(s)


def test_truck_logged_correctly(db, actors):
    evs = derive_events(db, object_id="truck-blue-1")
    ins = [e for e in evs if e.type == "IN"]
    outs = [e for e in evs if e.type == "OUT"]
    assert len(ins) == 2 and len(outs) == 2
    truth = actors["A2"]["transitions"]
    true_in = [_t(x["time"]) for x in truth if x["type"] == "IN"]
    true_out = [_t(x["time"]) for x in truth if x["type"] == "OUT"]
    for got, want in zip(ins + outs, true_in + true_out):
        assert not got.inferred
        assert abs((got.time - want).total_seconds()) <= 10, (got.time, want)


def test_owner_car_parked(db):
    parked = derive_events(db, object_id="car-white-1", event_type="PARKED")
    assert parked and parked[0].zone == "parking"
    assert parked[0].duration_s > 6 * 3600          # there all night


def test_red_car_on_road_has_no_in_event(db):
    assert "car-red-1" in db.object_ids()           # it WAS seen...
    assert not derive_events(db, object_id="car-red-1", event_type="IN")   # ...but never entered


def test_grey_car_inferred_in_covers_true_entry(db, actors):
    ins = derive_events(db, object_id="car-grey-1", event_type="IN")
    assert len(ins) == 1
    ev = ins[0]
    true_in = _t(actors["A5"]["transitions"][0]["time"])
    assert ev.inferred is True
    assert ev.window_start <= true_in <= ev.window_end
    assert ev.time == ev.window_end


def test_in_out_direction_for_person_at_gate(db):
    evs = derive_events(db, object_id="person-dark-1")
    types = [e.type for e in evs if e.type in ("IN", "OUT")]
    assert types == ["IN", "OUT"]


def test_border_flicker_creates_no_extra_events(settings):
    start = _t("2026-12-10T12:00:00")
    tr = EventTracker("person-dark-1", settings, CoverageIndex(), start)
    events = []
    for i in range(5):                               # standing on the road
        events += tr.add(Sighting(object_id="person-dark-1", t=start + timedelta(seconds=i), x_m=0, y_m=-5))
    for i in range(5, 40):                           # wobbling right on the gate line
        y = 0.3 if i % 2 else -0.3
        events += tr.add(Sighting(object_id="person-dark-1", t=start + timedelta(seconds=i), x_m=0, y_m=y))
    assert [e for e in events if e.type in ("IN", "OUT")] == []


def test_real_crossing_is_detected_with_hysteresis(settings):
    start = _t("2026-12-10T12:00:00")
    tr = EventTracker("car-blue-1", settings, CoverageIndex(), start)
    events = []
    for i in range(10):                              # drives from the road through the gate
        events += tr.add(Sighting(object_id="car-blue-1", t=start + timedelta(seconds=i),
                                  x_m=0, y_m=-8 + 2.5 * i))
    ins = [e for e in events if e.type == "IN"]
    assert len(ins) == 1 and not ins[0].inferred
    assert ins[0].time == start + timedelta(seconds=4)   # first sighting past the gate line (y=2)
