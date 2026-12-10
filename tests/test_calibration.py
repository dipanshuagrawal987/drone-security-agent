"""Pitch calibration: on synthetic data made with a known pitch, it is recovered within 5 deg."""
import math
import random
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from src.cloud.calibration import ImageTrack, TrackPoint, calibrate, image_tracks
from src.cloud.camera import CameraModel, DroneState, ground_to_pixel
from src.cloud.georef import local_to_gps
from src.edge.auair_source import GtBox
from src.models import Box

ORIGIN = {"lat": 56.2062, "lon": 10.1880}
CAM = CameraModel(1920, 1080, 80.0, 150.0)
T0 = datetime(2019, 8, 29, 9, 12)


def synthetic_tracks(true_pitch, n_objects=12, seconds=30, noise_px=2.0, seed=0):
    """Parked objects on flat ground, seen by a drone that climbs from 12 m to 28 m
    while drifting a little, with the camera at `true_pitch`."""
    rnd = random.Random(seed)
    heading = 65.0
    # Put the parked objects where the camera actually looks.
    fwd = 20.0 / max(0.2, math.tan(math.radians(true_pitch)))
    hx, hy = math.sin(math.radians(heading)), math.cos(math.radians(heading))
    objects = [(fwd * hx + rnd.uniform(-8, 8), fwd * hy + rnd.uniform(-8, 8)) for _ in range(n_objects)]
    tracks = [ImageTrack("car") for _ in objects]
    for i in range(seconds * 5):
        t = T0 + timedelta(seconds=i / 5)
        alt = 12 + 16 * i / (seconds * 5)
        x, y = 0.05 * i, -0.02 * i
        lat, lon = local_to_gps(x, y, ORIGIN)
        drone = DroneState(x, y, alt, heading, true_pitch)
        for tr, obj in zip(tracks, objects):
            uv = ground_to_pixel(obj, drone, CAM)
            if uv is None:
                continue
            u, v = uv[0] + rnd.gauss(0, noise_px), uv[1] + rnd.gauss(0, noise_px)
            tr.points.append(TrackPoint(t, Box(x=u - 30, y=v - 40, w=60, h=40), lat, lon, alt, heading))
    return [t for t in tracks if len(t.points) > 10]


@pytest.mark.parametrize("true_pitch", [25, 40, 60, 80])
def test_recovers_known_pitch_within_5_deg(true_pitch):
    tracks = synthetic_tracks(true_pitch)
    assert len(tracks) >= 5
    res = calibrate(tracks, ORIGIN, 1920, 1080, pitches=range(10, 91, 5), hfovs=(80,), base_camera=CAM)
    assert abs(res.pitch_deg - true_pitch) <= 5
    assert res.tracks_used >= 5
    assert res.median_error_px < 10


def test_hovering_without_height_change_is_not_used():
    tracks = synthetic_tracks(40)
    for tr in tracks:                       # flatten the height: no information about the pitch
        for p in tr.points:
            p.altitude_m = 20.0
            p.lat, p.lon = ORIGIN["lat"], ORIGIN["lon"]
    res = calibrate(tracks, ORIGIN, 1920, 1080, pitches=range(10, 91, 5), hfovs=(80,), base_camera=CAM)
    assert res.tracks_used == 0


def test_moving_objects_are_not_used():
    tracks = synthetic_tracks(40)
    for tr in tracks:                       # make every object slide 40 px per frame: not parked
        for k, p in enumerate(tr.points):
            p.box = Box(x=p.box.x + 40 * k, y=p.box.y, w=p.box.w, h=p.box.h)
    res = calibrate(tracks, ORIGIN, 1920, 1080, pitches=range(10, 91, 5), hfovs=(80,), base_camera=CAM)
    assert res.tracks_used == 0


def _frame(i, boxes):
    tel = SimpleNamespace(lat=ORIGIN["lat"], lon=ORIGIN["lon"], altitude_m=20.0, heading_deg=0.0)
    return SimpleNamespace(time=T0 + timedelta(seconds=i / 5), telemetry=tel,
                           gt_boxes=[GtBox(category=c, box=b) for c, b in boxes])


def test_image_tracks_link_overlapping_boxes():
    frames = [_frame(i, [("Car", Box(x=100 + 3 * i, y=200, w=80, h=40)),
                         ("Human", Box(x=900, y=500 - 2 * i, w=20, h=40)),
                         ("Car", Box(x=1500, y=800, w=80, h=40))]) for i in range(20)]
    tracks = image_tracks(frames)
    assert sorted(len(t.points) for t in tracks) == [20, 20, 20]
    assert {t.object_type for t in tracks} == {"car", "person"}


def test_image_tracks_break_after_a_gap():
    frames = [_frame(i, [("Car", Box(x=100, y=200, w=80, h=40))]) for i in range(5)]
    frames += [_frame(i, [("Car", Box(x=100, y=200, w=80, h=40))]) for i in range(30, 35)]   # 5 s later
    assert len(image_tracks(frames, max_gap_s=3.0)) == 2
