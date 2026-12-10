"""Outage handling: rows queue on the edge, arrive late, but nothing changes."""
from datetime import datetime

from src.edge.edge_runner import EdgeStats, run_edge


def _parse(t):
    return datetime.fromisoformat(t)


def test_outage_rows_delayed_but_all_arrive_in_order(scenario_dir, ground_truth, settings, tmp_path):
    outage = (_parse(ground_truth["outage"][0]), _parse(ground_truth["outage"][1]))
    frames = scenario_dir / "frames.jsonl"

    with_outage, stats = [], EdgeStats()
    for b in run_edge(frames, settings, outages=[outage], alarm_path=tmp_path / "a.jsonl", stats=stats):
        with_outage.extend(b.rows)
    no_outage = []
    for b in run_edge(frames, settings, outages=[], alarm_path=tmp_path / "b.jsonl"):
        no_outage.extend(b.rows)

    # Every row arrives, none lost or duplicated.
    assert [r.row_id for r in with_outage] == [r.row_id for r in no_outage]
    # Rows are still in time order after the queue is released.
    times = [r.time for r in with_outage]
    assert times == sorted(times)
    # Rows from inside the outage were delayed; rows outside were not.
    delayed = [r for r in with_outage if outage[0] <= r.time < outage[1]]
    assert delayed and all(r.queued_seconds > 0 for r in delayed)
    assert all(r.queued_seconds == 0 for r in with_outage if r.time >= outage[1])
    assert stats.max_upload_delay_s >= 14 * 60


def test_cloud_results_identical_with_and_without_outage(scenario_dir, pipeline_run, tmp_path):
    """Same sightings whether or not the link went down (late rows are re-ordered)."""
    from src.cloud.pipeline import run_scenario_pipeline
    db_outage = pipeline_run[0]
    db_clean, _ = run_scenario_pipeline(scenario_dir, db_path=tmp_path / "clean.db",
                                        track_path=tmp_path / "track.json",
                                        alarm_path=tmp_path / "alarms.jsonl", outages=[])
    q = "SELECT object_id, t, round(x_m, 3), round(y_m, 3) FROM sightings ORDER BY t, object_id, x_m"
    assert db_outage.query(q) == db_clean.query(q)
