"""Frame index: query by time or by object."""
from datetime import datetime

from src.cloud.events import derive_events
from src.cloud.frame_index import get_frame_index


def _t(s):
    return datetime.fromisoformat(s)


def test_query_by_time(db):
    fi = get_frame_index(db)
    recs = fi.frames_by_time(_t("2026-12-10T23:58:00"), _t("2026-12-10T23:58:59"))
    assert len(recs) == 60
    assert all(_t("2026-12-10T23:58:00") <= r.time <= _t("2026-12-10T23:58:59") for r in recs)
    assert recs[0].description.startswith(f"Frame {recs[0].frame_no} (23:58:00): drone ")


def test_no_frames_while_docked(db):
    fi = get_frame_index(db)
    assert fi.frames_by_time(_t("2026-12-11T01:00:00"), _t("2026-12-11T01:30:00")) == []


def test_show_all_truck_events_only_trucks(db):
    fi = get_frame_index(db)
    recs = fi.frames_by_object("truck")
    assert recs
    assert all(any(o["object_id"].startswith("truck-") for o in r.objects) for r in recs)
    truck_times = {s.t for s in db.sightings(id_prefix="truck-")}
    assert {r.time for r in recs} == truck_times
    evs = derive_events(db, object_type="truck")
    assert evs and all(e.object_id.startswith("truck-") for e in evs)


def test_describe_frame_mentions_loitering_person(db):
    alert = [a for a in db.alerts() if a.rule_id == "PERSON_LOITER"][0]
    text = get_frame_index(db).describe_frame(t=alert.t)
    assert "person-dark-1 at main gate, stationary" in text
    assert text.endswith("Gate covered.")
