"""Agent tools on the fixture run database: valid JSON with total_count, filters, caps, errors as data."""
import json

import pytest

from src.agent.tools import TOOL_SPECS, AgentTools, run_tool, summarise_result
from src.cloud.db import CloudDB


@pytest.fixture()
def tools(fixture_db):
    return AgentTools(fixture_db)


def _args_for(name: str, tools: AgentTools) -> dict:
    if name == "get_track":
        return {"object_id": tools.db.object_ids()[0]}
    if name == "describe_frame":
        return {"time": "09:18:15"}
    return {}


def test_every_tool_returns_json_with_total_count(tools):
    assert len(TOOL_SPECS) == 11
    for spec in TOOL_SPECS:
        out = run_tool(tools, spec["name"], _args_for(spec["name"], tools))
        assert "error" not in out, (spec["name"], out)
        assert "total_count" in out, spec["name"]
        json.dumps(out)                                   # serialisable for the model
        assert summarise_result(out)


def test_tool_specs_are_well_formed():
    for spec in TOOL_SPECS:
        assert spec["description"] and spec["parameters"]["type"] == "object"
        assert "zone" not in json.dumps(spec).lower()     # no zones anywhere (BUILD_SPEC_V2)


def test_overview_and_objects_agree(tools):
    ov = tools.flight_overview()
    objs = tools.list_objects()
    assert ov["total_count"] == objs["total_count"] == len(tools.db.object_ids())
    assert ov["start"].startswith("2019-08-29 09:18:09") and "public roads" in ov["data"]
    o = objs["objects"][0]
    assert {"object_id", "name", "first_seen", "times_seen", "closest_m", "events"} <= set(o)


def test_event_filters_and_counts(tools):
    allev = tools.get_events()
    assert allev["total_count"] > 0
    cars = tools.get_events(object_type="car")
    assert cars["total_count"] and all(e["object_id"].startswith("car-") for e in cars["events"])
    app = tools.get_events(event_type="appeared")
    assert all(e["type"] == "APPEARED" for e in app["events"])
    assert tools.count_events(event_type="APPEARED")["count"] == app["total_count"]
    stops = tools.get_events(event_type="STOPPED", order_by="duration")["events"]
    durations = [e["duration_s"] or 0 for e in stops]
    assert durations == sorted(durations, reverse=True)


def test_times_are_read_on_the_flight_date(tools):
    assert tools.parse_time("09:18").isoformat() == "2019-08-29T09:18:00"
    assert tools.parse_time("09:18", is_end=True).second == 59
    assert tools.parse_time("09:18:15").isoformat() == "2019-08-29T09:18:15"
    later = tools.get_events(start="09:18:20")
    assert all(e["time"] >= "2019-08-29 09:18:20" for e in later["events"])


def test_errors_come_back_as_data(tools):
    assert "error" in run_tool(tools, "no_such_tool", {})
    assert "error" in run_tool(tools, "get_events", {"event_type": "IN"})          # old zone event type
    assert "error" in run_tool(tools, "get_events", {"start": "quarter past nine"})
    assert "error" in run_tool(tools, "get_track", {"object_id": "car-pink-99"})
    assert "error" in run_tool(tools, "get_track", {})


def test_lists_are_capped(fixture_db):
    fixture_db.set_meta("settings_overrides", {"agent": {"list_cap": 2}})
    try:
        out = AgentTools(fixture_db).get_events()
        assert out["returned"] == 2 and out["truncated"] and out["total_count"] > 2
    finally:
        fixture_db.set_meta("settings_overrides", {})


def test_alerts_have_reasons_and_recommendations(tools):
    out = tools.get_alerts()
    assert out["total_count"] == len(tools.db.alerts())
    assert all(a["reason"] for a in out["alerts"])
    serious = tools.get_alerts(severity="high,critical")["alerts"]
    assert serious and all(isinstance(a["recommendation"], dict) for a in serious)


def test_coverage_and_spot(tools):
    s = tools.db.sightings()[0]
    out = tools.get_coverage(x_m=s.x_m, y_m=s.y_m)
    assert out["total_count"] == len(out["gaps"]) and out["spot"]["seconds_in_view"] > 0


def test_frames_and_description(tools):
    out = tools.frames(object_type="car")
    assert out["total_count"] > 0 and all(any(o.startswith("car-") for o in f["objects"]) for f in out["frames"])
    d = tools.describe_frame(time="09:18:15")
    assert d["description"].startswith("Frame ") and "start point" in d["description"]


def test_compare_stages(tools, fixture_runs):
    out = tools.compare_stages()
    assert out["accuracy_centre_in_label"]["recall"] == 1.0 and out["accuracy_iou50"]["recall"] == 0.0
    assert set(out["summary"]) == {"detector", "downstream", "colour", "position"}
    (fixture_runs / "20190829091111" / "comparison.json").rename(fixture_runs / "c.json")
    try:
        assert "note" in AgentTools(CloudDB(tools.db.path)).compare_stages()
    finally:
        (fixture_runs / "c.json").rename(fixture_runs / "20190829091111" / "comparison.json")


def test_descriptions_tool_on_a_reference_run_explains_there_are_none(tools):
    out = tools.get_object_descriptions()
    assert out["total_count"] == 0 and "only uploaded runs" in out["note"]
