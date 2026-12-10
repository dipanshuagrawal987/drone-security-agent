"""Typed text frames, in the assignment's own format."""
from src.edge.text_parser import parse, parse_line, parse_text_frames


def test_brief_example_truck_at_gate():
    dets = parse("Frame 1: blue truck at gate")
    assert len(dets) == 1
    d = dets[0]
    assert (d.type, d.colour, d.landmark) == ("truck", "blue", "gate")
    assert d.landmark_position == (0.0, 5.0)


def test_multiple_objects_in_one_line():
    dets = parse("Frame 7: person near main gate, white car in parking")
    assert [(d.type, d.colour, d.landmark) for d in dets] == [
        ("person", "unknown", "main gate"), ("car", "white", "parking")]


def test_time_location_line():
    p = parse_line("Time 00:01, location: gate")
    assert p.kind == "time" and p.time_text == "00:01" and p.location == "gate"
    assert p.detections == []


def test_synonyms():
    d = parse("Frame 3: silver lorry by the warehouse")[0]
    assert (d.type, d.colour, d.landmark) == ("truck", "grey", "warehouse")


def test_garbage_gives_empty_list_no_exception():
    for junk in ["", "asdfgh", "Frame x: ???", "Frame 2: purple elephant at moon", None, "12345"]:
        assert parse(junk) == []
    p = parse_line("hello world")
    assert p.warnings


def test_text_frames_timing_and_midnight():
    text = "Time 23:59, location: gate\nFrame 1: person at gate\nFrame 2: person at gate\n" \
           "Time 00:01, location: gate\nFrame 3: person at gate"
    frames, warnings = parse_text_frames(text)
    assert not warnings
    times = [f["time"] for f in frames]
    assert times == ["2026-12-10T23:59:00", "2026-12-10T23:59:01", "2026-12-11T00:01:00"]
    assert frames[0]["telemetry_text"]["location_zone"] == "main_gate"
