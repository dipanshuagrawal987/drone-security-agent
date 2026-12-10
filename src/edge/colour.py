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
    hsv = _rgb_to_hsv(crop)
    votes: dict[str, int] = {}
    for h, s, v in hsv:
        b = _bucket_for(h, s, v, person)
        votes[b] = votes.get(b, 0) + 1
    best = max(votes, key=votes.get)
    return best, votes[best] / len(hsv)
