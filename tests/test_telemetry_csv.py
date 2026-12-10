"""Telemetry CSV validation (BUILD_SPEC_V3 Section 2): plain-English errors, never silently continue."""
from datetime import datetime, timedelta

import pytest

from src.edge.telemetry_csv import TelemetryError, TelemetryRecord, load_telemetry, write_telemetry

T0 = datetime(2019, 8, 29, 9, 17, 45)


def make(tmp_path, n=10, step=0.2, alt=20.0, drop=(), extra_rows=(), mutate=None, header=None):
    frames = tmp_path / "frames"
    frames.mkdir()
    recs = []
    for i in range(n):
        name = f"f{i:04d}.jpg"
        (frames / name).write_bytes(b"\xff\xd8 not a real jpeg")
        recs.append(TelemetryRecord(name, T0 + timedelta(seconds=i * step), 56.2062 + i * 1e-6, 10.188,
                                    alt, 64.0))
    if mutate:
        mutate(recs)
    rows = [r for i, r in enumerate(recs) if i not in drop] + list(extra_rows)
    csv = tmp_path / "telemetry.csv"
    write_telemetry(csv, rows, include_pitch=False)
    if header:
        text = csv.read_text(encoding="utf-8").splitlines()
        csv.write_text("\n".join([header] + text[1:]) + "\n", encoding="utf-8")
    return csv, frames


def test_valid_file_passes(tmp_path):
    csv, frames = make(tmp_path)
    t = load_telemetry(csv, frames)
    s = t.summary()
    assert s["frames"] == 10 and s["duration_s"] == 1.8 and s["frame_rate"] == 5.0
    assert s["altitude_m"] == (20.0, 20.0) and not t.warnings


def test_missing_rows_over_one_second_is_an_error(tmp_path):
    csv, frames = make(tmp_path, n=20, drop=set(range(3, 12)))      # 9 frames x 0.2 s = 1.8 s missing
    with pytest.raises(TelemetryError, match=r"9 frame\(s\) have no telemetry row"):
        load_telemetry(csv, frames)


def test_short_gap_is_interpolated_with_a_warning(tmp_path):
    csv, frames = make(tmp_path, n=10, drop={4, 5})                  # 0.4 s missing
    t = load_telemetry(csv, frames)
    assert len(t.records) == 10 and [r.interpolated for r in t.records].count(True) == 2
    r4, r3, r6 = t.records[4], t.records[3], t.records[6]
    assert r3.time < r4.time < r6.time and r3.lat < r4.lat < r6.lat
    assert t.warnings and "interpolated" in t.warnings[0]


def test_row_without_frame_is_an_error(tmp_path):
    ghost = TelemetryRecord("ghost.jpg", T0 + timedelta(seconds=10), 56.2, 10.18, 20.0, 64.0)
    csv, frames = make(tmp_path, extra_rows=[ghost])
    with pytest.raises(TelemetryError, match="have no frame in the folder, e.g. ghost.jpg"):
        load_telemetry(csv, frames)


def test_time_must_strictly_increase(tmp_path):
    def back(recs):
        recs[5].time = recs[4].time
    csv, frames = make(tmp_path, mutate=back)
    with pytest.raises(TelemetryError, match="Times must strictly increase"):
        load_telemetry(csv, frames)


def test_millimetre_altitudes_are_caught(tmp_path):
    csv, frames = make(tmp_path, alt=21574.0)
    with pytest.raises(TelemetryError, match="looks like millimetres"):
        load_telemetry(csv, frames)


@pytest.mark.parametrize("lat, lon", [(95.0, 10.0), (56.0, 200.0), (0.0, 0.0)])
def test_bad_gps_is_caught(tmp_path, lat, lon):
    def bad(recs):
        recs[3].lat, recs[3].lon = lat, lon
    csv, frames = make(tmp_path, mutate=bad)
    with pytest.raises(TelemetryError, match="GPS position"):
        load_telemetry(csv, frames)


def test_missing_column_is_explained(tmp_path):
    csv, frames = make(tmp_path, header="image_name,time,lat,lon,altitude_m,heading")
    with pytest.raises(TelemetryError, match="missing the column\\(s\\) heading_deg"):
        load_telemetry(csv, frames)


def test_round_trip_keeps_full_precision(tmp_path):
    csv, frames = make(tmp_path)
    t = load_telemetry(csv, frames)
    out = tmp_path / "copy.csv"
    write_telemetry(out, t.records)
    t2 = load_telemetry(out, frames)
    assert [(r.time, r.lat, r.lon, r.altitude_m, r.heading_deg) for r in t2.records] == \
           [(r.time, r.lat, r.lon, r.altitude_m, r.heading_deg) for r in t.records]
