"""Thumbnails: small JPEGs of chosen frames with boxes and object IDs drawn.

Made by scripts/run_auair.py (on the laptop, which has OpenCV and the AU-AIR
zips) and committed with the run, so the hosted dashboard can show them
without the dataset. The dashboard only reads the JPEG files.

Which frames (BUILD_SPEC_V2 4.6), in this order until the size budget
(runs.thumbs_max_mb) is used up:
  1. frames with an alert
  2. frames with an event
  3. one frame every runs.thumb_every_s seconds
Each frame is saved once, with every reason listed in thumbs/index.json.

Drawing: a coloured box and the object ID for every object the cloud placed;
a thin grey box marked "not placed" for boxes the cloud skipped (cut off by
the frame edge, too far away, or implausibly large).
"""
from __future__ import annotations

import bisect
import json
from datetime import datetime, timedelta
from pathlib import Path

TYPE_COLOURS_BGR = {"person": (40, 40, 230), "car": (230, 160, 30), "van": (30, 200, 230),
                    "truck": (200, 60, 200), "bus": (60, 200, 60), "bike": (0, 140, 255)}


def _nearest(times: list[datetime], t: datetime, max_s: float) -> int | None:
    k = bisect.bisect_left(times, t)
    best = None
    for i in (k - 1, k):
        if 0 <= i < len(times):
            d = abs((times[i] - t).total_seconds())
            if d <= max_s and (best is None or d < best[0]):
                best = (d, i)
    return None if best is None else best[1]


def choose_frames(frame_times: list[datetime], alerts, events, every_s: float,
                  max_snap_s: float = 2.0) -> list[tuple[int, str]]:
    """[(index into frame_times, reason)] in priority order (may repeat an index)."""
    out: list[tuple[int, str]] = []
    for a in sorted(alerts, key=lambda a: a.t):
        i = _nearest(frame_times, a.t, max_snap_s)
        if i is not None:
            out.append((i, f"alert {a.rule_id} ({a.object_id or 'no object'})"))
    for e in sorted(events, key=lambda e: e.time):
        i = _nearest(frame_times, e.time, max_snap_s)
        if i is not None:
            out.append((i, f"event {e.type} ({e.object_id})"))
    step, next_t = timedelta(seconds=every_s), None
    for i, t in enumerate(frame_times):
        if next_t is None or t >= next_t:
            out.append((i, f"every {every_s:g} s"))
            next_t = t + step
    return out


def draw(image, rows, row_object: dict[str, str], frame_w: int, width_px: int, title: str):
    """Resize the frame to width_px and draw the boxes. Returns the new image."""
    import cv2

    h, w = image.shape[:2]
    scale_img = width_px / w
    thumb = cv2.resize(image, (width_px, max(1, round(h * scale_img))), interpolation=cv2.INTER_AREA)
    s = width_px / frame_w                       # boxes are in the ORIGINAL frame size
    for r in rows:
        if r.box is None:
            continue
        p1 = (int(r.box.x * s), int(r.box.y * s))
        p2 = (int((r.box.x + r.box.w) * s), int((r.box.y + r.box.h) * s))
        oid = row_object.get(r.row_id)
        if oid is None:
            cv2.rectangle(thumb, p1, p2, (150, 150, 150), 1)
            continue
        col = TYPE_COLOURS_BGR.get(r.object_type, (255, 255, 255))
        cv2.rectangle(thumb, p1, p2, col, 1)
        label = oid
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)
        x = min(p1[0], thumb.shape[1] - tw - 2)          # keep the label inside the picture
        y = p1[1] - 2 if p1[1] - 2 >= 14 + th else min(p2[1] + th + 2, thumb.shape[0] - 2)
        cv2.rectangle(thumb, (x, y - th - 1), (x + tw + 1, y + 1), col, -1)
        cv2.putText(thumb, label, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(thumb, (0, 0), (thumb.shape[1], 13), (0, 0, 0), -1)
    cv2.putText(thumb, title, (3, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
    return thumb


def write_thumbnails(out_dir: Path, frames, rows_by_frame: dict[int, list], row_object: dict[str, str],
                     alerts, events, dataset, settings: dict) -> dict:
    """Write thumbs/*.jpg and thumbs/index.json. Returns a small report."""
    import cv2

    r = settings["runs"]
    width, quality = int(r["thumb_width_px"]), int(r["thumb_quality"])
    budget = float(r["thumbs_max_mb"]) * 1e6
    tdir = Path(out_dir) / "thumbs"
    tdir.mkdir(parents=True, exist_ok=True)
    for old in tdir.glob("*.jpg"):
        old.unlink()
    times = [f.time for f in frames]
    wanted = choose_frames(times, alerts, events, float(r["thumb_every_s"]))
    index: dict[int, dict] = {}
    used, skipped = 0, 0
    for i, why in wanted:
        f = frames[i]
        if f.seq in index:
            if why not in index[f.seq]["reasons"]:
                index[f.seq]["reasons"].append(why)
            continue
        if used >= budget:
            skipped += 1
            continue
        img = dataset.read_image(f.image_name)
        n_placed = sum(1 for x in rows_by_frame.get(f.seq, []) if x.row_id in row_object)
        title = f"{f.time:%H:%M:%S}  frame {f.seq}  {n_placed} placed"
        thumb = draw(img, rows_by_frame.get(f.seq, []), row_object, f.image_width, width, title)
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            continue
        name = f"f{f.seq:05d}.jpg"
        (tdir / name).write_bytes(buf.tobytes())
        used += len(buf)
        index[f.seq] = {"file": name, "time": f.time.isoformat(), "reasons": [why]}
    (tdir / "index.json").write_text(json.dumps({str(k): v for k, v in sorted(index.items())}, indent=0),
                                     encoding="utf-8")
    return {"thumbnails": len(index), "thumbs_mb": round(used / 1e6, 2), "thumbs_skipped_budget": skipped}
