"""Georeferencing: GPS <-> local metres, and pixel -> ground position.

Positions are measured in local metres (+x east, +y north) from a fixed
reference point: the flight's start point (the GPS position of a session's
first frame; see BUILD_SPEC_V2 Section 4.4). The drone reports GPS. Over a few
hundred metres the Earth is flat enough that the simple "equirectangular"
approximation is accurate to millimetres, so no heavy GIS library is needed.

The reference point is always passed in explicitly as {"lat": ..., "lon": ...}:
there is no hidden default, so a position can never silently be measured from
the wrong place.
"""
from __future__ import annotations

import math

from src.models import UploadRow
from src.cloud.camera import DroneState, pixel_to_ground

EARTH_RADIUS_M = 6_371_000.0


def _origin(origin: dict) -> tuple[float, float]:
    if not origin:
        raise ValueError("a reference point {'lat': ..., 'lon': ...} is required "
                         "(the flight start point of the session)")
    return float(origin["lat"]), float(origin["lon"])


def gps_to_local(lat: float, lon: float, origin: dict) -> tuple[float, float]:
    lat0, lon0 = _origin(origin)
    x = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * EARTH_RADIUS_M
    return (x, y)


def local_to_gps(x: float, y: float, origin: dict) -> tuple[float, float]:
    lat0, lon0 = _origin(origin)
    lat = lat0 + math.degrees(y / EARTH_RADIUS_M)
    lon = lon0 + math.degrees(x / (EARTH_RADIUS_M * math.cos(math.radians(lat0))))
    return (lat, lon)


def drone_state_from(lat: float, lon: float, altitude_m: float, heading_deg: float,
                     pitch_deg: float, origin: dict) -> DroneState:
    x, y = gps_to_local(lat, lon, origin)
    return DroneState(x, y, altitude_m, heading_deg, pitch_deg)


def row_to_ground(row: UploadRow, origin: dict) -> tuple[float, float] | None:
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
                             row.heading_deg, row.pitch_deg, origin)
    u, v = row.box.bottom_centre()
    return pixel_to_ground(u, v, drone)
