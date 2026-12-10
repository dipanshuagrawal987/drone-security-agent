"""Camera coverage without zones: which ground patch was in view, and when (hand-built telemetry)."""
from datetime import datetime, timedelta

from src.cloud.camera import CameraModel
from src.cloud.coverage import CoverageIndex, build_coverage
from src.cloud.georef import local_to_gps
from src.models import TelemetryRow

ORIGIN = {"lat": 56.2062, "lon": 10.1880}
CAM = CameraModel(1920, 1080, 80.0, 150.0)
T0 = datetime(2019, 8, 29, 9, 14)


def tel(sec, x=0.0, y=0.0, alt=20.0, heading=0.0, pitch=90.0, state="hovering"):
    lat, lon = local_to_gps(x, y, ORIGIN)
    return TelemetryRow(time=T0 + timedelta(seconds=sec), frame_no=int(sec * 5), lat=lat, lon=lon,
                        altitude_m=alt, heading_deg=heading, pitch_deg=pitch, state=state)


def frames(start, end, **kw):
    """One telemetry row every 0.2 s (5 fps) from start to end seconds."""
    n = round((end - start) * 5)
    return [tel(start + i * 0.2, **kw) for i in range(n)]


def test_hovering_frames_merge_into_one_interval(settings):
    cov = build_coverage(frames(0, 10), settings, ORIGIN, CAM)
    assert len(cov) == 1
    iv = cov[0]
    assert iv.start_t == T0 and iv.end_t == T0 + timedelta(seconds=10)      # last frame + 0.2 s
    assert iv.footprint_wkt.startswith("POLYGON")
    assert abs(iv.centre_x_m) < 0.5 and abs(iv.centre_y_m) < 0.5            # looking straight down at the start point


def test_moving_turning_or_climbing_starts_a_new_interval(settings):
    for change in ({"x": 5.0}, {"heading": 30.0}, {"alt": 25.0}):
        cov = build_coverage(frames(0, 2) + frames(2, 4, **change), settings, ORIGIN, CAM)
        assert len(cov) == 2, change
        assert cov[0].end_t == cov[1].start_t                                # no hole between them


def test_gap_in_frames_is_a_real_gap(settings):
    cov = build_coverage(frames(0, 2) + frames(7, 9), settings, ORIGIN, CAM)
    idx = CoverageIndex(cov)
    assert len(cov) == 2
    assert idx.gaps(min_s=1) == [(T0 + timedelta(seconds=2), T0 + timedelta(seconds=7))]
    assert idx.at(T0 + timedelta(seconds=4)) is None


def test_was_watched_answers_by_place_and_time(settings):
    idx = CoverageIndex(build_coverage(frames(0, 5) + frames(5, 10, x=100.0), settings, ORIGIN, CAM))
    t_early, t_late = T0 + timedelta(seconds=2), T0 + timedelta(seconds=7)
    assert idx.was_watched(1.0, 1.0, t_early)          # under the drone while it hovered at the start point
    assert not idx.was_watched(1.0, 1.0, t_late)       # the drone had moved 100 m east
    assert idx.was_watched(100.0, 0.0, t_late)
    assert idx.watched_seconds(1.0, 1.0, T0, T0 + timedelta(seconds=10)) == 5.0
