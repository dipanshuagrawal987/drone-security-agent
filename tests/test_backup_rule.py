"""Edge backup rule (works offline): a person within the protected radius of the flight start point."""
import json
from datetime import datetime, timedelta

from src.cloud.camera import CameraModel
from src.edge.backup_rule import BackupRule
from src.models import Box, UploadRow

ORIGIN = {"lat": 56.2062, "lon": 10.1880}
CAM = CameraModel(1920, 1080, 80.0, 150.0)
T0 = datetime(2019, 8, 29, 9, 14)


def row(obj="person", colour="dark", t=T0, u=960, v=540, lat=ORIGIN["lat"], lon=ORIGIN["lon"]):
    """Drone 20 m above the start point looking straight down; the box's bottom-centre at (u, v)."""
    return UploadRow(row_id=f"r{t.timestamp()}{obj}", time=t, frame_no=1, object_type=obj, colour=colour,
                     confidence=1.0, drone_lat=lat, drone_lon=lon, altitude_m=20.0, heading_deg=0.0,
                     pitch_deg=90.0, box=Box(x=u - 10, y=v - 40, w=20, h=40))


def test_person_near_start_point_raises_alarm(settings, tmp_path):
    path = tmp_path / "edge_alarms.jsonl"
    rule = BackupRule(settings, ORIGIN, CAM, alarm_path=path)
    alarm = rule.check(row())
    assert alarm is not None and alarm.distance_m < 1.0
    assert alarm.message == "Edge alarm: person (dark) 0 m from the flight start point, 09:14."
    saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 1 and saved[0]["object_type"] == "person"      # written immediately


def test_vehicle_or_far_person_does_not_raise(settings):
    rule = BackupRule(settings, ORIGIN, CAM)
    assert rule.check(row(obj="car", colour="white")) is None
    # 20 m up looking straight down: the frame edge is ~16 m away; move the drone 40 m north instead
    far = row(lat=ORIGIN["lat"] + 40 / 111_195)
    assert rule.check(far) is None


def test_cooldown_per_type_ignores_colour_flips(settings):
    rule = BackupRule(settings, ORIGIN, CAM)
    assert rule.check(row()) is not None
    assert rule.check(row(t=T0 + timedelta(seconds=30))) is None                  # within 600 s
    assert rule.check(row(colour="light", t=T0 + timedelta(seconds=31))) is None  # colour flip: same alarm
    assert rule.check(row(colour="unknown", t=T0 + timedelta(seconds=40))) is None
    assert rule.check(row(t=T0 + timedelta(seconds=700))) is not None
    assert rule.alarms_written == 2
