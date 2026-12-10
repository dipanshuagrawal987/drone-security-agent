"""Camera-pitch calibration from parked objects (BUILD_SPEC_V2 Section 4.3).

AU-AIR does not record how far down the camera was pointing. We find it from
the data itself:

1. Follow each labelled object from frame to frame in the IMAGE (its box in
   one frame overlaps its box in the next; at 5 frames per second it barely
   moves). This gives "image tracks" without using any ground maths.
2. For a candidate camera pitch, turn every box of a track into a ground
   position (bottom-centre of the box, drone GPS + height + heading).
3. A parked car really stays in one place. If the pitch is right, its ground
   positions stay together even while the drone climbs, descends or drifts.
   If the pitch is wrong, the position "slides" as the drone's height
   changes.
4. How well a pitch fits is measured in PIXELS: take the track's median
   ground position, project it back into every frame with that pitch, and
   measure how far (in pixels) it lands from the box actually seen. This is
   the usual "reprojection error" of camera calibration. It is measured in
   pixels on purpose: a spread in metres is unfair, because a steeper
   camera or a narrower lens shrinks every ground distance and would always
   look "better".
5. Only tracks that look parked (they fit a single ground spot well at their
   best setting) and that saw the drone change height or position (otherwise
   every pitch fits equally well) are used. The setting with the smallest
   median error wins. The spread in metres is reported too, for the chosen
   setting, as plain evidence of positioning accuracy.

The same idea also tests a few field-of-view values, because pitch and field
of view both change how far away a pixel lands.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Sequence

import numpy as np

from src.cloud.camera import CameraModel, DroneState, pixel_to_ground
from src.cloud.georef import gps_to_local
from src.edge.class_mapping import iou, map_auair
from src.models import Box


@dataclass
class TrackPoint:
    time: datetime
    box: Box
    lat: float
    lon: float
    altitude_m: float
    heading_deg: float


@dataclass
class ImageTrack:
    object_type: str
    points: list[TrackPoint] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return (self.points[-1].time - self.points[0].time).total_seconds()

    def altitude_range_m(self) -> float:
        alts = [p.altitude_m for p in self.points]
        return max(alts) - min(alts)


def image_tracks(frames: Iterable, min_iou: float = 0.3, max_gap_s: float = 1.0) -> list[ImageTrack]:
    """Link labelled boxes of the same type from frame to frame by overlap.

    `frames` are AuairFrame objects with gt_boxes. Each box joins the live
    track (same type, seen within max_gap_s) whose last box overlaps it most,
    if the overlap (IoU) is at least min_iou; otherwise it starts a new track.
    """
    done: list[ImageTrack] = []
    live: list[ImageTrack] = []
    for fr in frames:
        tel = fr.telemetry
        live_now = []
        for tr in live:
            if (fr.time - tr.points[-1].time).total_seconds() <= max_gap_s:
                live_now.append(tr)
            else:
                done.append(tr)
        live = live_now
        pairs = []
        boxes = [(map_auair(g.category), g.box) for g in (fr.gt_boxes or [])]
        for i, (typ, box) in enumerate(boxes):
            if typ is None:
                continue
            for j, tr in enumerate(live):
                if tr.object_type == typ:
                    o = iou(box, tr.points[-1].box)
                    if o >= min_iou:
                        pairs.append((-o, i, j))
        pairs.sort()
        used_b, used_t = set(), set()
        for _, i, j in pairs:
            if i in used_b or j in used_t:
                continue
            used_b.add(i)
            used_t.add(j)
            live[j].points.append(TrackPoint(fr.time, boxes[i][1], tel.lat, tel.lon,
                                             tel.altitude_m, tel.heading_deg))
        for i, (typ, box) in enumerate(boxes):
            if typ is not None and i not in used_b:
                live.append(ImageTrack(typ, [TrackPoint(fr.time, box, tel.lat, tel.lon,
                                                        tel.altitude_m, tel.heading_deg)]))
    return done + live


def ground_points(track: ImageTrack, pitch_deg: float, cam: CameraModel, origin: dict,
                  frame_width: float, frame_height: float) -> np.ndarray:
    """Ground positions (metres from the origin) of a track for one camera setting."""
    sx, sy = cam.width / frame_width, cam.height / frame_height
    pts = []
    for p in track.points:
        x, y = gps_to_local(p.lat, p.lon, origin)
        u, v = p.box.bottom_centre()
        g = pixel_to_ground(u * sx, v * sy, DroneState(x, y, p.altitude_m, p.heading_deg, pitch_deg), cam)
        if g is not None:
            pts.append(g)
    return np.array(pts) if pts else np.zeros((0, 2))


def spread_m(points: np.ndarray) -> float:
    """Median distance of the points from their median point (robust to a bad box)."""
    if len(points) < 2:
        return float("inf")
    centre = np.median(points, axis=0)
    return float(np.median(np.linalg.norm(points - centre, axis=1)))


def reprojection_error_px(track: ImageTrack, pitch_deg: float, cam: CameraModel, origin: dict,
                          frame_width: float, frame_height: float) -> tuple[float, float]:
    """(median pixel error, ground spread in metres) of a track for one camera setting.

    Pixels are measured in the original frame (frame_width x frame_height).
    """
    pts = ground_points(track, pitch_deg, cam, origin, frame_width, frame_height)
    if len(pts) < 2:
        return float("inf"), float("inf")
    gx, gy = np.median(pts, axis=0)
    sx, sy = cam.width / frame_width, cam.height / frame_height
    errs = []
    for p in track.points:
        x, y = gps_to_local(p.lat, p.lon, origin)
        uv = _project((gx, gy), DroneState(x, y, p.altitude_m, p.heading_deg, pitch_deg), cam)
        if uv is None:
            continue
        u0, v0 = p.box.bottom_centre()
        errs.append(math.hypot(uv[0] / sx - u0, uv[1] / sy - v0))
    if len(errs) < 2:
        return float("inf"), float("inf")
    return float(np.median(errs)), spread_m(pts)


def _project(point_xy: tuple[float, float], drone: DroneState, cam: CameraModel):
    """Like camera.ground_to_pixel, but also returns points just outside the frame."""
    from src.cloud.camera import _rotation
    rot = _rotation(drone.yaw, drone.pitch)
    rel = np.array([point_xy[0] - drone.x, point_xy[1] - drone.y, -drone.altitude])
    fwd, right, down = rot.T @ rel
    if fwd <= 1e-6:
        return None
    return (cam.cx + cam.focal_px * right / fwd, cam.cy + cam.focal_px * down / fwd)


@dataclass
class CalibrationResult:
    pitch_deg: float
    hfov_deg: float
    median_error_px: float         # at the chosen setting
    median_spread_m: float         # at the chosen setting (plain-language accuracy evidence)
    tracks_used: int
    table: dict                    # {(hfov, pitch): median pixel error}
    spread_table: dict             # {(hfov, pitch): median spread in metres}
    per_track: list[dict]          # [{"type", "duration_s", "alt_range_m", "moved_m", "error_by_pitch", "spread_by_pitch"}]


def _informative(track: ImageTrack, origin: dict, min_alt_range_m: float, min_move_m: float) -> tuple[bool, float]:
    xy = np.array([gps_to_local(p.lat, p.lon, origin) for p in track.points])
    moved = float(np.max(np.linalg.norm(xy - xy[0], axis=1)))
    return track.altitude_range_m() >= min_alt_range_m or moved >= min_move_m, moved


def calibrate(tracks: Sequence[ImageTrack], origin: dict, frame_width: float, frame_height: float,
              pitches: Sequence[float] = tuple(range(45, 91, 5)),
              hfovs: Sequence[float] = (80.0,),
              base_camera: CameraModel | None = None,
              min_duration_s: float = 10.0, min_alt_range_m: float = 2.0, min_move_m: float = 3.0,
              stationary_max_px: float = 12.0, max_points: int = 60) -> CalibrationResult:
    """Pick the (field of view, pitch) with the smallest median reprojection error.

    A track is used when it lasted at least min_duration_s, the drone climbed
    or descended at least min_alt_range_m or drifted at least min_move_m during
    it (so a wrong pitch shows up), and at its best setting a single ground
    spot explains its boxes within stationary_max_px (it looks parked, not
    driving). Long tracks are thinned to max_points evenly spaced boxes.
    """
    base = base_camera or CameraModel(width=int(frame_width), height=int(frame_height))
    grid = [(h, p) for h in hfovs for p in pitches]
    scored: list[dict] = []
    for tr in tracks:
        if tr.duration_s < min_duration_s:
            continue
        ok, moved = _informative(tr, origin, min_alt_range_m, min_move_m)
        if not ok:
            continue
        if len(tr.points) > max_points:
            idx = np.linspace(0, len(tr.points) - 1, max_points).round().astype(int)
            tr = ImageTrack(tr.object_type, [tr.points[i] for i in idx])
        err, spr = {}, {}
        for h, p in grid:
            cam = CameraModel(base.width, base.height, h, base.max_range_m)
            err[(h, p)], spr[(h, p)] = reprojection_error_px(tr, p, cam, origin, frame_width, frame_height)
        scored.append({"track": tr, "moved": moved, "err": err, "spr": spr})
    used = [d for d in scored if min(d["err"].values()) <= stationary_max_px]

    def _med(key, field_):
        vals = [d[field_][key] for d in used if math.isfinite(d[field_][key])]
        return float(np.median(vals)) if vals else float("inf")

    table = {k: _med(k, "err") for k in grid}
    spread_table = {k: _med(k, "spr") for k in grid}
    best = min(grid, key=lambda k: (table[k], abs(k[1] - 60)))
    per_track = [{"type": d["track"].object_type, "duration_s": round(d["track"].duration_s, 1),
                  "alt_range_m": round(d["track"].altitude_range_m(), 1), "moved_m": round(d["moved"], 1),
                  "error_by_pitch": {p: round(d["err"][(best[0], p)], 1) for p in pitches},
                  "spread_by_pitch": {p: round(d["spr"][(best[0], p)], 2) for p in pitches}}
                 for d in used]
    return CalibrationResult(pitch_deg=float(best[1]), hfov_deg=float(best[0]),
                             median_error_px=table[best], median_spread_m=spread_table[best],
                             tracks_used=len(used), table=table, spread_table=spread_table,
                             per_track=per_track)
