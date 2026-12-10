"""GPS <-> local metres, and row -> ground position."""
import random
from datetime import datetime

import pytest

from src.cloud.georef import gps_to_local, local_to_gps, row_to_ground
from src.models import Box, UploadRow
from src.cloud.camera import DroneState, ground_to_pixel

# Any fixed reference point works for these tests; a mid-latitude one is used so
# the east-west scaling (cos latitude) is actually exercised.
REF = {"lat": 56.15, "lon": 10.20}


def test_gps_local_round_trip():
    rng = random.Random(3)
    for _ in range(200):
        x, y = rng.uniform(-500, 500), rng.uniform(-500, 500)
        lat, lon = local_to_gps(x, y, REF)
        x2, y2 = gps_to_local(lat, lon, REF)
        assert abs(x - x2) < 0.1 and abs(y - y2) < 0.1


def test_reference_point_is_required():
    with pytest.raises(ValueError):
        gps_to_local(56.15, 10.20, None)


def _row(**kw):
    base = dict(row_id="1-0", time=datetime(2019, 8, 29, 9, 11), frame_no=1, object_type="truck",
                colour="blue", confidence=0.9, drone_lat=0.0, drone_lon=0.0, altitude_m=40,
                heading_deg=0, pitch_deg=60)
    base.update(kw)
    return UploadRow(**base)


def test_landmark_position_bypasses_camera():
    # Nonsense drone position on purpose: a given ground position must be used as-is.
    row = _row(drone_lat=-80.0, drone_lon=10.0, landmark_position=(0.0, 5.0))
    assert row_to_ground(row, REF) == (0.0, 5.0)


def test_camera_row_uses_box_bottom_centre():
    drone = DroneState(0, 28, 40, 180, 60)
    target = (3.0, 4.0)
    u, v = ground_to_pixel(target, drone)
    lat, lon = local_to_gps(drone.x, drone.y, REF)
    row = _row(drone_lat=lat, drone_lon=lon, heading_deg=180,
               box=Box(x=u - 20, y=v - 30, w=40, h=30))
    gx, gy = row_to_ground(row, REF)
    assert abs(gx - target[0]) < 0.1 and abs(gy - target[1]) < 0.1
