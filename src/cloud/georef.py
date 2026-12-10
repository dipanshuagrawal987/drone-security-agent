"""Georeferencing: GPS <-> local metres, and pixel -> ground position.

The property map uses local metres (origin at the main gate). The drone
reports GPS. Over a few hundred metres the Earth is flat enough that the
simple "equirectangular" approximation is accurate to millimetres, so no
heavy GIS library is needed.
"""
from __future__ import annotations

import math

from src.config import get_property_map
from src.models import UploadRow
from src.sim.camera import DroneState, pixel_to_ground

EARTH_RADIUS_M = 6_371_000.0


def _origin(origin: dict | None) -> tuple[float, float]:
    o = origin or get_property_map()["geo_origin"]
    return float(o["lat"]), float(o["lon"])


def gps_to_local(lat: float, lon: float, origin: dict | None = None) -> tuple[float, float]:
    lat0, lon0 = _origin(origin)
    x = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * EARTH_RADIUS_M
    return (x, y)


def local_to_gps(x: float, y: float, origin: dict | None = None) -> tuple[float, float]:
    lat0, lon0 = _origin(origin)
    lat = lat0 + math.degrees(y / EARTH_RADIUS_M)
    lon = lon0 + math.degrees(x / (EARTH_RADIUS_M * math.cos(math.radians(lat0))))
    return (lat, lon)


def drone_state_from(lat: float, lon: float, altitude_m: float, heading_deg: float,
                     pitch_deg: float) -> DroneState:
    x, y = gps_to_local(lat, lon)
    return DroneState(x, y, altitude_m, heading_deg, pitch_deg)


def row_to_ground(row: UploadRow) -> tuple[float, float] | None:
    """Ground position (metres) of the object in an upload row.

    Text-mode rows already carry a landmark position, so the camera maths is
    skipped. Camera rows use the bottom-centre of the box (where the object
    touches the ground) and the drone pose at that moment.
    """
    if row.landmark_position is not None:
        return (float(row.landmark_position[0]), float(row.landmark_position[1]))
    if row.box is None:
        return None
    drone = drone_state_from(row.drone_lat, row.drone_lon, row.altitude_m,
                             row.heading_deg, row.pitch_deg)
    u, v = row.box.bottom_centre()
    return pixel_to_ground(u, v, drone)
