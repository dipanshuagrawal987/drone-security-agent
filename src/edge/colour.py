"""Colour handling on the edge.

Colour is part of an object's identity (truck-BLUE-1), so a wrong colour
creates a wrong object. Rule of thumb for precision: if we are not sure, we
say "unknown" instead of guessing.

Two parts:
  * finalise_colour()            - used for every detection: low confidence -> "unknown"
  * classify_colour_from_image() - only for real video (optional): estimates the
                                   colour of a crop after correcting the white
                                   balance with a patch of road surface.
"""
from __future__ import annotations

import numpy as np

from src.config import get_settings

BUCKETS = ("white", "black", "grey", "red", "blue", "green", "yellow", "dark", "light", "unknown")

# Words people (or other systems) may use, mapped to our buckets.
SYNONYMS = {"gray": "grey", "silver": "grey", "navy": "blue", "maroon": "red",
            "orange": "red", "gold": "yellow", "beige": "white", "cream": "white"}


def normalise_colour(name: str | None) -> str:
    if not name:
        return "unknown"
    n = name.strip().lower()
    n = SYNONYMS.get(n, n)
    return n if n in BUCKETS else "unknown"


def finalise_colour(colour: str, confidence: float, threshold: float | None = None) -> str:
    """Return the colour bucket, or 'unknown' if the confidence is too low."""
    if threshold is None:
        threshold = float(get_settings()["colour"]["confidence_threshold"])
    if confidence < threshold:
        return "unknown"
    return normalise_colour(colour)


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB (0..1) -> HSV with H in degrees, S and V in 0..1."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    diff = mx - mn
    h = np.zeros_like(mx)
    mask = diff > 1e-9
    rm = mask & (mx == r)
    gm = mask & (mx == g) & ~rm
    bm = mask & ~rm & ~gm
    h[rm] = (60 * ((g[rm] - b[rm]) / diff[rm]) + 360) % 360
    h[gm] = 60 * ((b[gm] - r[gm]) / diff[gm]) + 120
    h[bm] = 60 * ((r[bm] - g[bm]) / diff[bm]) + 240
    s = np.where(mx > 1e-9, diff / np.maximum(mx, 1e-9), 0.0)
    return np.stack([h, s, mx], axis=-1)


def _bucket_for(h: float, s: float, v: float, person: bool) -> str:
    """The colour rules for ONE pixel (kept as the readable reference; the
    vectorised _buckets() below applies exactly the same rules to many pixels)."""
    if person:                                  # clothing: only dark / light
        return "dark" if v < 0.45 else "light"
    if v < 0.2:
        return "black"
    if s < 0.2:
        return "white" if v > 0.75 else "grey"
    if h < 20 or h >= 330:
        return "red"
    if h < 75:
        return "yellow"
    if h < 170:
        return "green"
    if h < 270:
        return "blue"
    return "red"


def _buckets(hsv: np.ndarray, person: bool) -> np.ndarray:
    """Same rules as _bucket_for, for an (N, 3) array of HSV pixels at once."""
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    if person:
        return np.where(v < 0.45, "dark", "light")
    conditions = [v < 0.2, (s < 0.2) & (v > 0.75), s < 0.2,
                  (h < 20) | (h >= 330), h < 75, h < 170, h < 270]
    choices = ["black", "white", "grey", "red", "yellow", "green", "blue"]
    return np.select(conditions, choices, default="red")


def classify_colour_from_image(crop_bgr: np.ndarray, reference_bgr: np.ndarray | None = None,
                               person: bool = False) -> tuple[str, float]:
    """Colour bucket and confidence for an image crop (BGR, uint8, like OpenCV).

    reference_bgr is a patch of road surface. Roads are roughly neutral grey,
    so any colour cast in it comes from the light / camera. We remove that cast
    from the crop ("gray-world" white balance) before looking at the hue.
    Confidence = share of pixels that agree with the winning bucket.
    """
    crop = crop_bgr.reshape(-1, 3).astype(np.float64)[:, ::-1] / 255.0   # -> RGB
    if crop.size == 0:
        return "unknown", 0.0
    if reference_bgr is not None and reference_bgr.size:
        ref = reference_bgr.reshape(-1, 3).astype(np.float64)[:, ::-1].mean(axis=0) / 255.0
        # Scale each channel so the road comes out neutral grey, keeping its
        # brightest channel unchanged (so bright objects stay bright).
        gains = ref.max() / np.maximum(ref, 1e-6)
        crop = np.clip(crop * gains, 0.0, 1.0)
    labels = _buckets(_rgb_to_hsv(crop), person)
    names, counts = np.unique(labels, return_counts=True)
    best = int(np.argmax(counts))
    return str(names[best]), float(counts[best]) / len(labels)


# ---------------------------------------------------------------------------
# Real frames (AU-AIR): colour of one detected box
# ---------------------------------------------------------------------------

def road_reference(image_bgr: np.ndarray, band_frac: float, max_saturation: float = 0.25,
                   min_share: float = 0.05) -> np.ndarray | None:
    """White-balance reference for a frame, taken from road-like pixels in its bottom band.

    From a drone looking down at a road, the bottom of the frame is usually
    road surface, which is close to neutral grey. Only near-grey pixels
    (saturation below max_saturation, not black, not blown out) are used,
    so grass, bushes or a red car in that band cannot tint the reference.
    If fewer than min_share of the band's pixels look like road (for
    example the camera looks over a roundabout with grass at the bottom),
    None is returned and the frame is read WITHOUT white balance; a wrong
    reference is worse than none (it turned grey cars "blue" in testing).
    Returns a 1x1x3 BGR patch, the shape classify_colour_from_image expects.
    """
    h = image_bgr.shape[0]
    band = image_bgr[int(h * (1.0 - band_frac)):, :, :].reshape(-1, 3)
    band = band[::7]                                        # a sample is plenty for a median
    f = band.astype(np.float64) / 255.0
    mx, mn = f.max(axis=1), f.min(axis=1)
    sat = np.where(mx > 1e-9, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    road_like = (sat < max_saturation) & (mx > 0.15) & (mx < 0.95)
    if road_like.mean() < min_share:
        return None
    return np.median(band[road_like], axis=0).reshape(1, 1, 3)


def colour_for_box(image_bgr: np.ndarray, box, object_type: str, frame_width: int, frame_height: int,
                   reference_bgr: np.ndarray | None, settings: dict | None = None) -> tuple[str, float]:
    """Colour bucket ("unknown" if not sure) and its confidence for one box.

    box is in the frame's ORIGINAL pixel size (frame_width x frame_height);
    the image may be a smaller copy (the test fixture), so the box is scaled.
    Rules (BUILD_SPEC_V2 4.2):
      * boxes smaller than min_box_px on the short side -> "unknown" (too few pixels)
      * persons: only the upper part of the box is used (clothing, not legs/shadow)
      * vehicles: only the central part of the box is used. A box around a car
        also contains road and shadow at its edges, which drags the vote
        towards "grey"; the middle is mostly roof and bonnet.
      * confidence below the colour threshold -> "unknown"
    """
    s = settings or get_settings()
    c = s["edge"]["colour"]
    if min(box.w, box.h) < float(c["min_box_px"]):
        return "unknown", 0.0
    sx = image_bgr.shape[1] / frame_width
    sy = image_bgr.shape[0] / frame_height
    if object_type == "person":
        bx, by, bw, bh = box.x, box.y, box.w, box.h * float(c["person_upper_frac"])
    else:
        f = float(c["vehicle_inner_frac"])
        bx, by = box.x + box.w * (1 - f) / 2, box.y + box.h * (1 - f) / 2
        bw, bh = box.w * f, box.h * f
    x0, x1 = int(round(bx * sx)), int(round((bx + bw) * sx))
    y0, y1 = int(round(by * sy)), int(round((by + bh) * sy))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(image_bgr.shape[1], x1), min(image_bgr.shape[0], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return "unknown", 0.0
    crop = image_bgr[y0:y1, x0:x1]
    step = max(1, int(np.ceil(max(crop.shape[0], crop.shape[1]) / float(c["max_crop_px"]))))
    crop = crop[::step, ::step]                 # fewer pixels, same colour mix
    colour, conf = classify_colour_from_image(crop, reference_bgr, person=(object_type == "person"))
    return finalise_colour(colour, conf, float(s["colour"]["confidence_threshold"])), conf
