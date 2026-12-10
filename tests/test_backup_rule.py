"""The edge's offline alarm must fire for A6 even while the internet is down."""
import json
from datetime import datetime, timedelta

from src.edge.edge_runner import EdgeStats, run_edge


def test_edge_alarm_written_during_outage(scenario_dir, actors, settings, tmp_path):
    a6_in = datetime.fromisoformat(actors["A6"]["transitions"][0]["time"])
    outage = (a6_in - timedelta(minutes=5), a6_in + timedelta(minutes=10))
    alarm_path = tmp_path / "edge_alarms.jsonl"
    stats = EdgeStats()
    release_batch = None
    for batch in run_edge(scenario_dir / "frames.jsonl", settings, outages=[outage],
                          alarm_path=alarm_path, stats=stats):
        if batch.alarms:
            release_batch = batch
            # At the moment the queued data is finally uploaded, the local alarm
            # file must ALREADY contain the alarm (it was written offline).
            lines = [json.loads(x) for x in alarm_path.read_text().splitlines() if x.strip()]
            assert lines, "alarm was not written locally"
            break
    assert release_batch is not None
    alarm = release_batch.alarms[0]
    assert alarm.object_type == "person" and alarm.zone == "restricted"
    assert outage[0] <= alarm.time < outage[1]          # raised during the outage
    assert release_batch.sent_time >= outage[1]           # but uploaded only afterwards
    assert alarm.queued_seconds > 0


def test_no_alarm_outside_night(settings, tmp_path):
    frames = [{"frame_no": 1, "time": "2026-12-10T15:00:00",
               "text": "Frame 1: person in warehouse",
               "telemetry_text": {"location": "warehouse", "location_zone": "restricted",
                                  "position": (40.0, 82.0)}}]
    batches = list(run_edge(frames, settings, alarm_path=tmp_path / "a.jsonl"))
    assert all(not b.alarms for b in batches)
