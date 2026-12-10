"""Camera geometry: the maths that turns pixels into map positions."""
import random

from src.cloud.camera import DroneState, camera_footprint, ground_to_pixel, pixel_to_ground


def test_round_trip_ground_pixel_ground():
    rng = random.Random(1)
    checked = 0
    for _ in range(400):
        drone = DroneState(rng.uniform(-40, 40), rng.uniform(0, 60), rng.uniform(25, 60),
                           rng.uniform(0, 360), rng.uniform(40, 80))
        p = (drone.x + rng.uniform(-80, 80), drone.y + rng.uniform(-80, 80))
        px = ground_to_pixel(p, drone)
        if px is None:
            continue
        back = pixel_to_ground(px[0], px[1], drone)
        assert back is not None
        assert abs(back[0] - p[0]) < 0.5 and abs(back[1] - p[1]) < 0.5
        checked += 1
    assert checked > 50  # make sure we actually tested many visible points


def test_point_behind_camera_is_none():
    drone = DroneState(0, 0, 40, 0, 60)       # facing north
    assert ground_to_pixel((0, -30), drone) is None   # 30 m south = behind


def test_pixel_above_horizon_is_none():
    drone = DroneState(0, 0, 40, 0, 10)       # camera almost level
    assert pixel_to_ground(640, 0, drone) is None    # top of image looks at the sky


def test_footprint_is_valid_polygon_in_front():
    drone = DroneState(0, 28, 40, 180, 60)    # main gate hover, facing south
    fp = camera_footprint(drone)
    assert fp.is_valid and fp.area > 100
    # The centre of the view (about 23 m ahead = south) is inside the footprint.
    from shapely.geometry import Point
    assert fp.contains(Point(0, 5))
    assert not fp.contains(Point(0, 40))      # behind the drone


def test_footprint_clips_near_horizontal_rays():
    drone = DroneState(0, 0, 40, 0, 5)        # nearly level camera
    fp = camera_footprint(drone)
    assert fp.is_valid
    minx, miny, maxx, maxy = fp.bounds
    assert maxy <= 150.5                      # far corners clipped at max range
