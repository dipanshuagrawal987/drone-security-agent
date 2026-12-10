"""Zones: which part of the property a ground position is in.

Zones are never stored in the database. They are recomputed from a position
and the property map whenever needed, so changing the map instantly changes
every answer without re-processing data.
"""
from __future__ import annotations

from functools import lru_cache

from shapely.geometry import Point, Polygon
from shapely.prepared import prep

from src.config import get_property_map


@lru_cache(maxsize=1)
def zone_polygons() -> list[tuple[str, Polygon]]:
    """(zone_id, polygon) in map order. Loaded once (module-level cache)."""
    return [(z["zone_id"], Polygon(z["polygon"])) for z in get_property_map()["zones"]]


@lru_cache(maxsize=1)
def _prepared() -> list[tuple[str, object]]:
    return [(zid, prep(poly)) for zid, poly in zone_polygons()]


@lru_cache(maxsize=1)
def zone_info() -> dict[str, dict]:
    return {z["zone_id"]: z for z in get_property_map()["zones"]}


def zone_of(x: float, y: float) -> str:
    """Zone id for a point. Border points go to the first zone in map order;
    points outside every polygon (e.g. beyond the back fence) are 'outside'."""
    pt = Point(x, y)
    for zid, prepared in _prepared():
        if prepared.covers(pt):
            return zid
    return "outside"


def is_inside_property(zone_id: str) -> bool:
    return zone_id != "outside"


def zone_label(zone_id: str) -> str:
    """Human-friendly zone name, e.g. 'main_gate' -> 'main gate'."""
    info = zone_info().get(zone_id)
    return info["label"] if info else zone_id.replace("_", " ")


def watch_zones() -> list[str]:
    return list(get_property_map()["watch_zones"])


def parking_zones() -> list[str]:
    return list(get_property_map()["parking_zones"])


def landmark_position(name: str) -> tuple[float, float] | None:
    lm = get_property_map()["landmarks"]
    key = name.strip().lower()
    if key in lm:
        return (float(lm[key][0]), float(lm[key][1]))
    return None
