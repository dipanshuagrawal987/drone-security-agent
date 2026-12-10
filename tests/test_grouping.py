"""Grouping: object IDs from type + colour + plausible distance (hand-built detections and the fixture)."""
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.cloud.camera import CameraModel
from src.cloud.chain import run_chain
from src.cloud.grouping import Grouper
from src.config import session_config
from src.edge.auair_source import AuairDataset
from src.edge.detector import GroundTruthDetector
from src.edge.edge_runner import run_edge

T0 = datetime(2019, 8, 29, 9, 14)
FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"


def feed(g, frames):
    """frames: list of lists of (type, colour, x, y), one list per frame at 5 fps."""
    out = []
    for i, dets in enumerate(frames):
        out += g.process_frame(T0 + timedelta(seconds=i / 5), dets)
    return out


def test_moving_car_keeps_one_id(settings):
    out = feed(Grouper(settings), [[("car", "white", 2.0 * i, 10.0)] for i in range(25)])   # 10 m/s
    assert {s.object_id for s in out} == {"car-white-1"} and len(out) == 25


def test_two_look_alikes_in_one_frame_get_different_ids(settings):
    out = feed(Grouper(settings), [[("car", "white", 0, 10), ("car", "white", 30, 10)]] * 10)
    assert {s.object_id for s in out} == {"car-white-1", "car-white-2"}


def test_unknown_colour_does_not_split_a_car(settings):
    colours = ["white", "unknown", "white", "unknown", "unknown", "white"] * 4
    out = feed(Grouper(settings), [[("car", c, 5.0, 10.0 + 0.3 * i)] for i, c in enumerate(colours)])
    assert {s.object_id for s in out} == {"car-white-1"} and len(out) == len(colours)


def test_colour_is_decided_by_majority_of_known_votes(settings):
    colours = ["unknown", "grey", "unknown", "grey", "grey"]
    out = feed(Grouper(settings, confirm_n=5), [[("car", c, 5.0, 10.0)] for c in colours])
    assert {s.object_id for s in out} == {"car-grey-1"}


def test_all_unknown_gives_unknown_id(settings):
    out = feed(Grouper(settings), [[("van", "unknown", 5.0, 10.0)]] * 5)
    assert {s.object_id for s in out} == {"van-unknown-1"}


def test_parked_car_cannot_jump_to_a_look_alike(settings):
    g = Grouper(settings)
    parked = [[("car", "white", 10.0, 10.0)] for _ in range(25)]                 # 5 s parked
    other = [[("car", "white", 50.0, 10.0)] for _ in range(10)]                  # its box vanishes; a look-alike 40 m away
    out = feed(g, parked + other)
    ids = Counter(s.object_id for s in out)
    assert ids == {"car-white-1": 25, "car-white-2": 10}


def test_id_is_reused_for_a_new_visit(settings):
    g = Grouper(settings)
    first = [[("car", "red", 10.0, 10.0)] for _ in range(10)]
    gap = [[] for _ in range(5 * 30)]                                            # 30 s out of view
    back = [[("car", "red", 80.0, 40.0)] for _ in range(10)]
    out = feed(g, first + gap + back)
    assert {s.object_id for s in out} == {"car-red-1"}


def test_one_off_noise_is_not_logged(settings):
    g = Grouper(settings)
    out = feed(g, [[("bike", "blue", 0, 0)], [], [], [], [], [], [], [], [], [], [], []])
    assert out == [] and g.stats["noise_dropped"] == 1


@pytest.fixture(scope="module")
def fixture_chain(settings):
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    sc = session_config(SESSION)
    cam = CameraModel(1920, 1080, sc["hfov_deg"], 150)
    batches = list(run_edge(ds.iter_frames(SESSION, pitch_deg=sc["pitch_deg"]), GroundTruthDetector(), ds,
                            settings=settings))
    return run_chain(batches, settings, sc["reference_point"], cam), batches


def test_fixture_one_sighting_per_id_per_frame(fixture_chain):
    res, _ = fixture_chain
    per_frame = Counter((s.t, s.object_id) for s in res.sightings)
    assert res.sightings and max(per_frame.values()) == 1


def test_fixture_car_keeps_one_id_across_frames(fixture_chain):
    res, _ = fixture_chain
    counts = Counter(s.object_id for s in res.sightings if s.object_id.startswith("car-"))
    # 100 frames (20 s) of a parked-car scene: the best-seen car keeps one ID for most of it
    assert counts.most_common(1)[0][1] >= 60
    assert len(counts) <= 6
