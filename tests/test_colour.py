"""Colour buckets, the 'unknown' rule and the real-image classifier."""
import numpy as np

from src.edge.colour import classify_colour_from_image, finalise_colour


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
