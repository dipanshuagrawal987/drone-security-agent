"""Movement relative to the flight start point, on hand-built sightings (BUILD_SPEC_V2 4.4, 8)."""
import math
import random
from datetime import datetime, timedelta

import pytest

from src.cloud.motion import analyse, bearing_deg, compass, split_stretches
from src.models import Sighting

T0 = datetime(2019, 8, 29, 9, 14, 0)
FPS = 5


def path(oid, points, start=T0, fps=FPS):
    """points: list of (x, y), one per frame at `fps`."""
    return [Sighting(object_id=oid, t=start + timedelta(seconds=i / fps), x_m=x, y_m=y)
            for i, (x, y) in enumerate(points)]


def straight(frm, to, seconds, fps=FPS):
    n = int(seconds * fps)
    return [(frm[0] + (to[0] - frm[0]) * i / n, frm[1] + (to[1] - frm[1]) * i / n) for i in range(n + 1)]


def types(res):
    return [e.type for e in res.events]


def test_straight_path_towards_reference_gives_one_approaching(settings):
    # 60 m south-west of the start point, driving straight at it at 10 m/s, stopping 10 m short.
    pts = straight((-42.4, -42.4), (-7.1, -7.1), 5)
    res = analyse("car-white-1", path("car-white-1", pts), settings)
    assert types(res).count("APPROACHING") == 1           # not repeated every frame
    assert "MOVING_AWAY" not in types(res)
    ev = next(e for e in res.events if e.type == "APPROACHING")
    assert ev.time == T0                                   # when the trend started
    assert ev.detected_at - ev.time >= timedelta(seconds=3)
    assert ev.details["direction"] == "NE"
    assert ev.details["speed_kmh"] == pytest.approx(36, abs=2)    # 10 m/s
    assert not ev.inferred


def test_moving_away(settings):
    pts = straight((5, 0), (5, 60), 6)                     # due north, away
    res = analyse("truck-unknown-1", path("truck-unknown-1", pts), settings)
    ev = [e for e in res.events if e.type in ("APPROACHING", "MOVING_AWAY")]
    assert [e.type for e in ev] == ["MOVING_AWAY"]
    assert ev[0].details["direction"] == "N"


def test_approach_then_away_gives_one_of_each(settings):
    pts = straight((0, -50), (0, -5), 5) + straight((0, -5), (40, -5), 5)[1:] + straight((40, -5), (90, -5), 5)[1:]
    res = analyse("car-red-1", path("car-red-1", pts), settings)
    trend = [e.type for e in res.events if e.type in ("APPROACHING", "MOVING_AWAY")]
    assert trend == ["APPROACHING", "MOVING_AWAY"]


def test_jitter_does_not_create_events(settings):
    rnd = random.Random(1)
    pts = [(20 + rnd.uniform(-1, 1), 30 + rnd.uniform(-1, 1)) for _ in range(5 * 40)]   # 40 s, +-1 m
    res = analyse("car-grey-1", path("car-grey-1", pts), settings)
    assert "APPROACHING" not in types(res) and "MOVING_AWAY" not in types(res)
    assert types(res) == ["APPEARED", "STOPPED", "LEFT_VIEW"]   # it is simply standing still


def test_person_standing_70s_gives_stopped_and_loiter(settings):
    pts = straight((0, -30), (0, -18), 4) + [(0, -18)] * (70 * FPS) + straight((0, -18), (0, -40), 4)[1:]
    res = analyse("person-dark-1", path("person-dark-1", pts), settings)
    assert types(res).count("STOPPED") == 1 and types(res).count("LOITER") == 1
    stop = next(e for e in res.events if e.type == "STOPPED")
    loiter = next(e for e in res.events if e.type == "LOITER")
    assert 69 <= stop.duration_s <= 72
    assert loiter.duration_s == stop.duration_s
    assert loiter.detected_at == loiter.time + timedelta(seconds=60)
    assert loiter.details["distance_m"] == pytest.approx(18, abs=0.5)
    assert stop.details["ended"] == "moved"
    # points inside the stop are marked stopped and have no direction
    still = [p for p in res.points if not p.moving]
    assert still and all(p.direction is None for p in still)


def test_vehicle_standing_70s_is_not_loitering(settings):
    pts = [(10, 10)] * (70 * FPS)
    res = analyse("van-white-1", path("van-white-1", pts), settings)
    assert "STOPPED" in types(res) and "LOITER" not in types(res)


def test_short_pause_is_not_a_stop(settings):
    pts = straight((0, 0), (20, 0), 4) + [(20, 0)] * (5 * FPS) + straight((20, 0), (40, 0), 4)[1:]
    assert "STOPPED" not in types(analyse("bike-unknown-1", path("bike-unknown-1", pts), settings))


def test_gap_gives_left_view_then_appeared(settings):
    a = path("car-blue-1", [(30, 0)] * 20)
    b = path("car-blue-1", [(30, 0)] * 20, start=T0 + timedelta(seconds=30))
    res = analyse("car-blue-1", a + b, settings)
    seq = [e.type for e in res.events if e.type in ("APPEARED", "LEFT_VIEW")]
    assert seq == ["APPEARED", "LEFT_VIEW", "APPEARED", "LEFT_VIEW"]
    second = [e for e in res.events if e.type == "APPEARED"][1]
    assert second.details["appearance"] == 2 and second.details["out_of_view_s"] >= 26
    left = res.events[1]
    assert left.detected_at == left.time + timedelta(seconds=settings["motion"]["max_obs_gap_s"])


def test_short_gap_keeps_one_stretch(settings):
    a = path("car-blue-1", [(30, 0)] * 10)
    b = path("car-blue-1", [(30, 0)] * 10, start=T0 + timedelta(seconds=6))
    assert len(split_stretches(a + b, settings["motion"]["max_obs_gap_s"])) == 1


def test_change_during_gap_is_inferred_with_window(settings):
    a = path("car-white-2", [(0, 60)] * 10)
    later = T0 + timedelta(seconds=40)
    b = path("car-white-2", [(0, 20)] * 10, start=later)
    res = analyse("car-white-2", a + b, settings)
    ev = next(e for e in res.events if e.type == "APPROACHING")
    assert ev.inferred and ev.window_end == later
    assert ev.window_start == a[-1].t


def test_stop_continuing_after_gap_is_inferred(settings):
    a = path("car-grey-2", [(10, 5)] * (20 * FPS))
    b = path("car-grey-2", [(10.5, 5)] * (20 * FPS), start=T0 + timedelta(seconds=50))
    res = analyse("car-grey-2", a + b, settings)
    stops = [e for e in res.events if e.type == "STOPPED"]
    assert len(stops) == 1 and stops[0].inferred
    assert stops[0].duration_s >= 65                     # covers both stretches


@pytest.mark.parametrize("dx,dy,expected", [
    (0, 1, "N"), (1, 1, "NE"), (1, 0, "E"), (1, -1, "SE"), (0, -1, "S"),
    (-1, -1, "SW"), (-1, 0, "W"), (-1, 1, "NW"), (0.2, 1, "N"), (1, 0.3, "E"),
])
def test_compass_directions(dx, dy, expected):
    assert compass(bearing_deg(dx, dy)) == expected


def test_speed_is_correct(settings):
    pts = straight((0, 100), (100, 100), 20)                # 5 m/s due east, 20 s
    res = analyse("car-black-1", path("car-black-1", pts), settings)
    mid = res.points[len(res.points) // 2]
    assert mid.speed_mps == pytest.approx(5.0, rel=0.05)
    assert mid.speed_kmh == pytest.approx(18.0, rel=0.05)
    assert mid.direction == "E" and mid.moving
    assert mid.distance_m == pytest.approx(math.hypot(mid.sx_m, 100), rel=0.01)
