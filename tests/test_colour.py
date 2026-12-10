"""Colour buckets, the 'unknown' rule and the real-image classifier."""
import numpy as np

from src.edge.colour import (_bucket_for, _buckets, _rgb_to_hsv, classify_colour_from_image,
                             colour_for_box, finalise_colour, road_reference)
from src.models import Box


def test_low_confidence_becomes_unknown():
    assert finalise_colour("blue", 0.9) == "blue"
    assert finalise_colour("blue", 0.55) == "unknown"
    assert finalise_colour("gray", 0.9) == "grey"


def _patch(bgr, n=12):
    return np.full((n, n, 3), bgr, dtype=np.uint8)


def test_classify_synthetic_colours():
    road = _patch((128, 128, 128))
    cases = {(200, 40, 30): "blue", (30, 30, 210): "red", (40, 190, 40): "green",
             (240, 240, 240): "white", (15, 15, 15): "black", (130, 130, 130): "grey",
             (20, 210, 230): "yellow"}
    for bgr, expected in cases.items():
        bucket, conf = classify_colour_from_image(_patch(bgr), road)
        assert bucket == expected, (bgr, bucket)
        assert conf > 0.9


def test_white_balance_removes_orange_street_light_cast():
    # Under orange sodium light a grey road looks orange and a white car looks yellowish.
    road_under_light = _patch((60, 120, 200))
    white_car_under_light = _patch((77, 153, 255))   # white x orange light
    bucket, _ = classify_colour_from_image(white_car_under_light, road_under_light)
    assert bucket == "white"
    bucket_no_wb, _ = classify_colour_from_image(white_car_under_light, None)
    assert bucket_no_wb != "white"       # without correction it would be wrong


def test_person_clothing_dark_light():
    assert classify_colour_from_image(_patch((30, 30, 30)), person=True)[0] == "dark"
    assert classify_colour_from_image(_patch((220, 220, 220)), person=True)[0] == "light"


def test_fast_buckets_match_the_readable_rules():
    rng = np.random.default_rng(0)
    hsv = _rgb_to_hsv(rng.random((5000, 3)))
    for person in (False, True):
        fast = _buckets(hsv, person)
        slow = [_bucket_for(h, s, v, person) for h, s, v in hsv]
        assert list(fast) == slow


def _frame_with_car(car_bgr):
    """A 1920x1080 grey road with one coloured car (and a road border around it)."""
    img = np.full((1080, 1920, 3), 110, dtype=np.uint8)
    img[400:500, 800:1000] = car_bgr
    return img


def test_colour_for_box_on_a_frame():
    img = _frame_with_car((200, 40, 30))                     # blue car (BGR)
    box = Box(x=790, y=390, w=220, h=120)                    # box a bit larger than the car
    colour, conf = colour_for_box(img, box, "car", 1920, 1080, road_reference(img, 0.15))
    assert colour == "blue" and conf > 0.9


def test_colour_for_box_scales_to_a_smaller_image():
    img = _frame_with_car((200, 40, 30))
    small = img[::3, ::3]                                    # 640 x 360 copy, box stays in 1920 px
    colour, _ = colour_for_box(small, Box(x=790, y=390, w=220, h=120), "car", 1920, 1080,
                               road_reference(small, 0.15))
    assert colour == "blue"


def test_grass_at_the_bottom_does_not_tint_colours():
    """Camera looking over a roundabout: the bottom band is grass, not road.
    The reference must be skipped, so a grey car stays grey (not 'blue')."""
    img = np.full((1080, 1920, 3), 110, dtype=np.uint8)
    img[900:, :] = (45, 120, 60)                             # green grass across the bottom band
    img[400:500, 800:1000] = (128, 128, 128)                 # grey car
    ref = road_reference(img, 0.15)
    assert ref is None
    colour, _ = colour_for_box(img, Box(x=800, y=400, w=200, h=100), "car", 1920, 1080, ref)
    assert colour == "grey"


def test_road_reference_ignores_a_red_car_in_the_band():
    img = np.full((1080, 1920, 3), 110, dtype=np.uint8)      # grey road
    img[950:1080, 100:700] = (30, 30, 210)                   # a red car in the bottom band
    ref = road_reference(img, 0.15)
    assert ref is not None and np.allclose(ref.ravel(), 110)


def test_tiny_box_is_unknown():
    img = _frame_with_car((200, 40, 30))
    assert colour_for_box(img, Box(x=800, y=400, w=15, h=40), "car", 1920, 1080, None) == ("unknown", 0.0)


def test_person_uses_upper_half_only():
    img = np.full((1080, 1920, 3), 110, dtype=np.uint8)
    img[300:350, 500:540] = (230, 230, 230)                  # light shirt (upper half)
    img[350:400, 500:540] = (20, 20, 20)                     # dark trousers (lower half)
    colour, _ = colour_for_box(img, Box(x=500, y=300, w=40, h=100), "person", 1920, 1080, None)
    assert colour == "light"
