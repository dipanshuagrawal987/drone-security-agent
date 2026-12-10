"""Frame renderer: turns the ground truth into simulated video frames.

Each frame in frames.jsonl contains what a real drone would produce:
  * a short text description (the "video", as the assignment allows)
  * telemetry (GPS, altitude, heading, camera pitch, state)
  * simulated detector output: object type, colour, confidence and a pixel box

The detector simulation imitates a tiny on-board model (YOLO-nano):
  * an object is only detected if it is inside the camera view
  * 5% of detections are randomly missed
  * boxes have a few pixels of noise
  * 3% of colours are wrong, and at night colour confidence drops
While the drone is docked no frames are produced, only a telemetry heartbeat.
"""
from __future__ import annotations

import json
import random
from datetime import timedelta
from pathlib import Path

from src.cloud.georef import local_to_gps
from src.cloud.zones import zone_label, zone_of
from src.config import SCENARIOS_DIR, is_night
from src.sim.camera import DroneState, default_camera, ground_to_pixel, pixel_to_ground, slant_depth
from src.sim.scenario import Scenario, generate, save_ground_truth

# Physical size (length, width, height) in metres, used to size the boxes.
SIZES = {"car": (4.5, 1.8, 1.5), "truck": (6.0, 2.3, 2.6), "van": (5.0, 2.0, 2.2),
         "bus": (11.0, 2.5, 3.2), "bike": (2.0, 0.7, 1.3), "person": (0.5, 0.5, 1.75)}
VEHICLE_COLOURS = ["white", "black", "grey", "red", "blue", "green", "yellow"]
PERSON_COLOURS = ["dark", "light"]


def _preposition(zone: str) -> str:
    return {"main_gate": "at", "outside": "on", "driveway": "on", "garage": "at"}.get(zone, "in")


def _telemetry(t, st: dict, cam) -> dict:
    lat, lon = local_to_gps(st["x"], st["y"])
    drone = DroneState(st["x"], st["y"], st["altitude"], st["heading"], st["pitch"])
    centre = pixel_to_ground(cam.cx, cam.cy, drone)
    label = zone_of(*centre) if centre and st["state"] != "docked" else None
    return {"time": t.isoformat(), "lat": round(lat, 7), "lon": round(lon, 7),
            "altitude_m": round(st["altitude"], 2), "heading_deg": round(st["heading"], 2),
            "pitch_deg": round(st["pitch"], 2), "location_label": label, "state": st["state"]}


def render(sc: Scenario, out_dir: Path | None = None) -> Path:
    """Write frames.jsonl (+ ground_truth.json) for a scenario. Returns the folder."""
    s = sc.settings
    out_dir = Path(out_dir or (SCENARIOS_DIR / sc.name))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_ground_truth(sc, out_dir)

    det_cfg = s["detector"]
    cam = default_camera()
    rng = random.Random(int(s["scenario"]["seed"]) + 101)
    step = timedelta(seconds=1.0 / float(s["scenario"]["sim_fps"]))
    heartbeat = int(s["drone"]["heartbeat_s"])

    t, n_frames = sc.start, 0
    with open(out_dir / "frames.jsonl", "w", encoding="utf-8") as fh:
        while t < sc.end:
            frame_no = int(round((t - sc.start).total_seconds() * float(s["scenario"]["sim_fps"])))
            st = sc.patrol.state_at(t)
            if st is None:
                t += step
                continue
            if st["state"] == "docked":
                if frame_no % heartbeat == 0:
                    fh.write(json.dumps({"kind": "heartbeat", "time": t.isoformat(),
                                         "telemetry": _telemetry(t, st, cam)}) + "\n")
                t += step
                continue

            drone = DroneState(st["x"], st["y"], st["altitude"], st["heading"], st["pitch"])
            telemetry = _telemetry(t, st, cam)
            detections, phrases = [], []
            night = is_night(t, s)
            for actor in sc.actors:
                pos = actor.position_at(t)
                if pos is None:
                    continue
                px = ground_to_pixel(pos, drone, cam)
                if px is None:
                    continue                       # not in view
                if rng.random() < det_cfg["miss_rate"]:
                    continue                       # detector missed it
                depth = max(1.0, slant_depth(pos, drone))
                length, width, height = SIZES.get(actor.type, (2, 2, 2))
                w = cam.focal_px * max(width, 0.7 * length) / depth
                h = cam.focal_px * (0.5 * length + 0.6 * height) / depth
                u = px[0] + rng.gauss(0, det_cfg["pixel_noise_px"])
                v = px[1] + rng.gauss(0, det_cfg["pixel_noise_px"])
                if not (0 <= u < cam.width and 0 <= v < cam.height):
                    continue
                colour = actor.colour
                if rng.random() < det_cfg["wrong_colour_rate"]:
                    pool = PERSON_COLOURS if actor.type == "person" else VEHICLE_COLOURS
                    colour = rng.choice([c for c in pool if c != actor.colour])
                colour_conf = actor.colour_conf + rng.uniform(-0.04, 0.04)
                if night:
                    colour_conf -= det_cfg["night_colour_penalty"]
                detections.append({
                    "type": actor.type, "colour": colour,
                    "confidence": round(rng.uniform(0.75, 0.97), 3),
                    "colour_confidence": round(colour_conf, 3),
                    "box": {"x": round(u - w / 2, 1), "y": round(v - h, 1),
                            "w": round(w, 1), "h": round(h, 1)},
                })
                z = zone_of(*pos)
                phrases.append(f"{colour} {actor.type} {_preposition(z)} {zone_label(z)}")

            where = zone_label(telemetry["location_label"]) if telemetry["location_label"] else "?"
            seen = ", ".join(phrases) if phrases else "no objects"
            frame = {"frame_no": frame_no, "time": t.isoformat(),
                     "text": f"Frame {frame_no}: {seen}; drone over {where}",
                     "telemetry": telemetry, "detections": detections}
            fh.write(json.dumps(frame) + "\n")
            n_frames += 1
            t += step
    return out_dir


def save_preview(sc: Scenario, out_dir: Path) -> Path | None:
    """Quick sanity picture of the map, patrol waypoints and actor paths (PNG)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:          # Pillow comes with Streamlit; skip quietly if absent
        return None
    from src.cloud.zones import zone_polygons
    from src.sim.scenario import WAYPOINTS

    scale, pad = 6, 30
    x0, y1 = -60, 115
    W, H = 120 * scale + 2 * pad, 135 * scale + 2 * pad + 160
    to_px = lambda x, y: (pad + (x - x0) * scale, pad + (y1 - y) * scale)  # noqa: E731
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    fills = {"outside": "#dddddd", "main_gate": "#ffd59e", "driveway": "#f1ead2",
             "parking": "#d8e8f7", "garage": "#e3d7f2", "back_yard": "#d9f0d3",
             "restricted": "#f7c6c6"}
    for zid, poly in zone_polygons():
        d.polygon([to_px(x, y) for x, y in poly.exterior.coords], fill=fills.get(zid, "#eee"),
                  outline="black")
        c = poly.centroid
        d.text(to_px(c.x - 6, c.y), zid, fill="black")
    colours = {"A1": "#888888", "A2": "#1f4fd1", "A3": "#222222", "A4": "#bbbbbb",
               "A5": "#666666", "A6": "#e07b00", "A7": "#d11f1f", "A8": "#5a3a1a"}
    for a in sc.actors:
        for keys in a.segments:
            d.line([to_px(x, y) for _, x, y in keys], fill=colours.get(a.actor_id, "black"), width=3)
        _, x, y = a.segments[0][-1]
        d.text(to_px(x + 1, y + 2), a.actor_id, fill="black")
    for name, (x, y, _) in WAYPOINTS.items():
        px, py = to_px(x, y)
        d.ellipse([px - 5, py - 5, px + 5, py + 5], fill="#ff00aa")
        d.text((px + 6, py - 6), f"wp:{name}", fill="#aa0077")
    ty = 135 * scale + 2 * pad
    for i, a in enumerate(sc.actors):
        d.text((pad, ty + 18 * i), f"{a.actor_id} {a.display_name}: {a.story}", fill="black")
    path = out_dir / "preview.png"
    img.save(path)
    return path


def ensure_scenario(name: str | None = None, out_dir: Path | None = None,
                    settings: dict | None = None, force: bool = False) -> Path:
    """Generate the scenario files if they do not exist yet. Returns the folder."""
    sc = generate(name, settings)
    folder = Path(out_dir or (SCENARIOS_DIR / sc.name))
    if force or not (folder / "frames.jsonl").exists():
        render(sc, folder)
        save_preview(sc, folder)
    return folder
