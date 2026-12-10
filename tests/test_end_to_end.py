"""Full pipeline on the demo night: fast enough and the right alerts per actor."""

EXPECTED_ALERTS = {
    ("truck-blue-1", "REPEAT_ENTRY"),        # A2: second delivery
    ("person-dark-1", "NIGHT_ENTRY"),        # A3: stepped into the gate at night
    ("person-dark-1", "PERSON_LOITER"),      # A3: loitering around midnight
    ("person-light-1", "NIGHT_ENTRY"),       # A6: came over the back fence
    ("person-light-1", "RESTRICTED_NIGHT"),  # A6: in the restricted area (cloud rule)
    (None, "EDGE_BACKUP"),                   # A6: the edge's own offline alarm
    ("car-grey-1", "NIGHT_ENTRY"),           # A5: inferred entry during the recharge
    (None, "GATE_UNWATCHED"),                # recharge absence > 30 min
}


def test_runs_fast(pipeline_run):
    _, _, seconds = pipeline_run
    assert seconds < 60


def test_expected_alert_set(db):
    got = {(a.object_id, a.rule_id) for a in db.alerts()}
    assert got == EXPECTED_ALERTS


def test_expected_objects(db):
    assert db.object_ids() == ["car-grey-1", "car-red-1", "car-white-1", "car-white-2",
                               "person-dark-1", "person-light-1", "truck-blue-1", "van-unknown-1"]


def test_report_counts(pipeline_run):
    _, report, _ = pipeline_run
    assert report["rows_dropped"] == 0
    assert report["max_upload_delay_s"] >= 14 * 60      # the 15-minute outage
    assert report["edge"]["peak_rss_mb"] < 4000         # edge fits a 4 GB device
