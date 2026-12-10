"""Object IDs: same type + colour = same object across visits, look-alikes get -2."""
from datetime import datetime, timedelta

from src.cloud.grouping import Grouper


def _t(s):
    return datetime.fromisoformat(s)


def test_blue_truck_two_visits_share_one_id(db, actors):
    trucks = [o for o in db.object_ids() if o.startswith("truck-")]
    assert trucks == ["truck-blue-1"]
    tr = actors["A2"]["transitions"]          # IN, OUT, IN, OUT
    first = db.sightings(object_id="truck-blue-1", start=_t(tr[0]["time"]), end=_t(tr[1]["time"]))
    second = db.sightings(object_id="truck-blue-1", start=_t(tr[2]["time"]), end=_t(tr[3]["time"]))
    assert first and second


def test_second_white_car_gets_its_own_id_while_first_is_parked(db, actors):
    tr = actors["A4"]["transitions"]
    a4_in, a4_out = _t(tr[0]["time"]), _t(tr[1]["time"])
    cw2 = db.sightings(object_id="car-white-2")
    assert cw2, "the visitor car never got car-white-2"
    assert all(a4_in - timedelta(minutes=2) <= s.t <= a4_out + timedelta(minutes=2) for s in cw2)
    # car-white-1 (the owner's car) is seen at the same moments, in the parking area.
    cw1_times = {s.t for s in db.sightings(object_id="car-white-1", start=a4_in, end=a4_out)}
    assert cw1_times & {s.t for s in cw2}
    assert all(s.x_m < -8 for s in db.sightings(object_id="car-white-1", start=a4_in, end=a4_out))


def test_unknown_colour_gets_its_own_id(db, settings):
    assert "van-unknown-1" in db.object_ids()       # A8: colour too unclear at night
    g = Grouper(settings, confirm_n=1)
    t = _t("2026-12-10T20:00:00")
    out = g.process_frame(t, [("car", "blue", 0, 0)])
    # Next frame: same spot, but the colour could not be read -> its own object.
    out += g.process_frame(t + timedelta(seconds=1), [("car", "unknown", 0.5, 0)])
    ids = {s.object_id for s in out}
    assert ids == {"car-blue-1", "car-unknown-1"}   # unknown is never merged with blue


def test_one_frame_colour_flip_is_corrected(settings):
    g = Grouper(settings)
    t = _t("2026-12-10T20:00:00")
    ids = []
    for i in range(8):
        colour = "red" if i == 5 else "white"         # detector gets one frame wrong
        ids += [s.object_id for s in g.process_frame(t + timedelta(seconds=i), [("car", colour, 1.0 * i, 0)])]
    assert set(ids) == {"car-white-1"} and len(ids) == 8


def test_one_off_noise_never_becomes_an_object(settings):
    g = Grouper(settings)
    t = _t("2026-12-10T20:00:00")
    ids = []
    ids += [s.object_id for s in g.process_frame(t, [("car", "green", 0, 0)])]   # wrong colour, first frame
    for i in range(1, 9):
        ids += [s.object_id for s in g.process_frame(t + timedelta(seconds=i), [("car", "white", 0, 0)])]
    assert "car-green-1" not in ids and ids.count("car-white-1") == 8
    assert g.stats["noise_dropped"] == 1
