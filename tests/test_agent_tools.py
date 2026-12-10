"""Every agent tool returns small, valid JSON with total_count, and respects filters."""
import json

from src.agent.tools import TOOL_SPECS, AgentTools, run_tool


def _ok(result):
    json.dumps(result)                      # must be JSON-serialisable
    assert "total_count" in result
    assert "error" not in result, result
    return result


def test_every_tool_runs_with_no_or_minimal_args(db):
    tools = AgentTools(db)
    for spec in TOOL_SPECS:
        args = {"object_id": "truck-blue-1"} if spec["name"] == "get_sightings" else {}
        if spec["name"] == "describe_frame":
            args = {"time": "23:58"}
        _ok(run_tool(tools, spec["name"], args))


def test_list_objects_filters(db):
    r = _ok(AgentTools(db).list_objects(object_type="car", colour="white"))
    assert {o["object_id"] for o in r["objects"]} == {"car-white-1", "car-white-2"}


def test_get_events_and_count_filters(db):
    t = AgentTools(db)
    r = _ok(t.get_events(object_type="truck", event_type="IN"))
    assert r["total_count"] == 2 and all(e["type"] == "IN" for e in r["events"])
    assert _ok(t.count_events(object_type="truck", colour="blue", event_type="IN"))["count"] == 2
    r = _ok(t.get_events(start="23:00", end="00:20"))
    in_out = [e for e in r["events"] if e["type"] in ("IN", "OUT")]
    assert in_out and all(e["object_id"] == "person-dark-1" for e in in_out)
    # Stays that overlap the window (the owner's car parked all night) are included too.
    assert any(e["type"] == "PARKED" and e["object_id"] == "car-white-1" for e in r["events"])


def test_get_alerts_filters(db):
    r = _ok(AgentTools(db).get_alerts(severity="critical"))
    assert r["total_count"] == 2 and all(a["severity"] == "critical" for a in r["alerts"])


def test_get_sightings_downsampled(db):
    r = _ok(AgentTools(db).get_sightings("car-white-1"))
    assert r["total_count"] > 50 and len(r["points"]) <= 50


def test_coverage_tool(db):
    r = _ok(AgentTools(db).get_coverage(zone="main_gate", start="00:30", end="01:50"))
    assert not r["watched_continuously"] and r["gaps"]
    assert max(g["minutes"] for g in r["gaps"]) > 45


def test_frames_tool_caps_lists(db):
    r = _ok(AgentTools(db).frames(object_type="truck"))
    assert r["total_count"] > 50 and len(r["frames"]) == 50 and r["truncated"]


def test_bad_arguments_come_back_as_errors(db):
    r = run_tool(AgentTools(db), "get_coverage", {"zone": "moon"})
    assert "error" in r and r["total_count"] == 0
    assert "error" in run_tool(AgentTools(db), "no_such_tool", {})
