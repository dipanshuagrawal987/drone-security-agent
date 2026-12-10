"""Position -> zone lookups on the property map."""
from src.cloud.zones import is_inside_property, zone_label, zone_of


def test_known_points():
    assert zone_of(0, 5) == "main_gate"
    assert zone_of(0, 20) == "driveway"
    assert zone_of(30, 45) == "driveway"
    assert zone_of(-30, 30) == "parking"
    assert zone_of(30, 15) == "garage"
    assert zone_of(-20, 80) == "back_yard"
    assert zone_of(40, 82) == "restricted"
    assert zone_of(0, -8) == "outside"


def test_outside_all_polygons_is_outside():
    assert zone_of(500, 500) == "outside"
    assert zone_of(40, 110) == "outside"     # beyond the back fence


def test_border_goes_to_first_match():
    assert zone_of(0, 0) == "main_gate"      # gate line belongs to the gate, not the road


def test_inside_property_and_labels():
    assert is_inside_property("parking")
    assert not is_inside_property("outside")
    assert zone_label("main_gate") == "main gate"
