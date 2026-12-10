"""Camera geometry for a drone looking at flat ground.

The drone's camera is modelled as a simple pinhole camera:
  * the drone is at (x, y) metres, `altitude` metres above flat ground (z = 0)
  * `yaw` is the heading in degrees: 0 = facing north (+y), 90 = east (+x)
  * `pitch` is how far the camera looks below the horizon (60 = steeply down)

Two directions are needed:
  * pixel_to_ground  - used by the cloud to turn "object at this pixel" into a
                       position on the ground, in metres from the flight start point
  * ground_to_pixel  - the reverse; used by tests and by pitch calibration to
                       check that the two directions agree

Both use the same rotation matrix, so they are exact inverses of each other
(tested by a round-trip test).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from shapely.geometry import Polygon

from src.config import get_settings


@dataclass(frozen=True)
class DroneState:
    x: float
    y: float
    altitude: float
    yaw: float      # degrees, 0 = north, clockwise positive
    pitch: float    # degrees below horizontal


@dataclass(frozen=True)
class CameraModel:
    width: int = 1280
    height: int = 720
    hfov_deg: float = 80.0
    max_range_m: float = 150.0

    @property
    def focal_px(self) -> float:
        # f = (W/2) / tan(hfov/2)
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)

    @property
    def cx(self) -> float:
        return self.width / 2.0

    @property
    def cy(self) -> float:
        return self.height / 2.0


def default_camera() -> CameraModel:
    c = get_settings()["camera"]
    return CameraModel(c["width"], c["height"], c["hfov_deg"], c["max_range_m"])


@lru_cache(maxsize=4096)
def _rotation(yaw: float, pitch: float) -> np.ndarray:
    """Rotation matrix whose columns are the camera axes in world coordinates.

    Camera frame axes: forward (optical axis), right (image +u), down (image +v).
    World frame: x east, y north, z up.
    """
    yw, pt = math.radians(yaw), math.radians(pitch)
    fwd_h = np.array([math.sin(yw), math.cos(yw), 0.0])        # horizontal heading
    right = np.array([math.cos(yw), -math.sin(yw), 0.0])       # 90 deg clockwise of heading
    forward = math.cos(pt) * fwd_h + math.sin(pt) * np.array([0.0, 0.0, -1.0])
    down = -math.sin(pt) * fwd_h + math.cos(pt) * np.array([0.0, 0.0, -1.0])
    return np.column_stack([forward, right, down])


def ground_to_pixel(point_xy: tuple[float, float], drone: DroneState,
                    cam: CameraModel | None = None) -> tuple[float, float] | None:
    """Where a ground point appears in the image, or None if it is not visible."""
    cam = cam or default_camera()
    rot = _rotation(drone.yaw, drone.pitch)
    rel = np.array([point_xy[0] - drone.x, point_xy[1] - drone.y, 0.0 - drone.altitude])
    fwd, right, down = rot.T @ rel
    if fwd <= 1e-6:                       # behind the camera
        return None
    u = cam.cx + cam.focal_px * right / fwd
    v = cam.cy + cam.focal_px * down / fwd
    if not (0.0 <= u < cam.width and 0.0 <= v < cam.height):
        return None
    return (float(u), float(v))


def _pixel_ray(u: float, v: float, drone: DroneState, cam: CameraModel) -> np.ndarray:
    rot = _rotation(drone.yaw, drone.pitch)
    cam_ray = np.array([1.0, (u - cam.cx) / cam.focal_px, (v - cam.cy) / cam.focal_px])
    return rot @ cam_ray


def pixel_to_ground(u: float, v: float, drone: DroneState,
                    cam: CameraModel | None = None) -> tuple[float, float] | None:
    """Ground position seen at pixel (u, v), or None if that ray never hits the ground."""
    cam = cam or default_camera()
    ray = _pixel_ray(u, v, drone, cam)
    if ray[2] >= -1e-9:                   # ray points at or above the horizon
        return None
    t = drone.altitude / -ray[2]
    return (float(drone.x + t * ray[0]), float(drone.y + t * ray[1]))


@lru_cache(maxsize=8192)
def _footprint_cached(drone: DroneState, cam: CameraModel) -> Polygon:
    corners = [(0, 0), (cam.width, 0), (cam.width, cam.height), (0, cam.height)]
    pts = []
    for u, v in corners:
        ray = _pixel_ray(u, v, drone, cam)
        horiz = np.array([ray[0], ray[1]])
        hnorm = float(np.linalg.norm(horiz)) or 1e-9
        if ray[2] < -1e-9:
            t = drone.altitude / -ray[2]
            gx, gy = drone.x + t * ray[0], drone.y + t * ray[1]
            if math.hypot(gx - drone.x, gy - drone.y) <= cam.max_range_m:
                pts.append((gx, gy))
                continue
        # Ray is near-horizontal or misses the ground: clip at max range.
        pts.append((drone.x + cam.max_range_m * horiz[0] / hnorm,
                    drone.y + cam.max_range_m * horiz[1] / hnorm))
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def camera_footprint(drone: DroneState, cam: CameraModel | None = None) -> Polygon:
    """The patch of ground the camera can see, as a shapely polygon (metres)."""
    cam = cam or default_camera()
    # Round the pose a little so identical hover poses share one cached polygon.
    key = DroneState(round(drone.x, 2), round(drone.y, 2), round(drone.altitude, 2),
                     round(drone.yaw, 1), round(drone.pitch, 1))
    return _footprint_cached(key, cam)


def slant_depth(point_xy: tuple[float, float], drone: DroneState) -> float:
    """Distance along the optical axis to a ground point (used for box sizes)."""
    rot = _rotation(drone.yaw, drone.pitch)
    rel = np.array([point_xy[0] - drone.x, point_xy[1] - drone.y, -drone.altitude])
    return float((rot.T @ rel)[0])
