"""Edge -> cloud upload queue: during an outage nothing is lost, and late data gives the same result."""
from datetime import datetime, timedelta
from pathlib import Path

from src.cloud.camera import CameraModel
from src.cloud.chain import run_chain
from src.config import session_config
from src.edge.auair_source import AuairDataset
from src.edge.detector import GroundTruthDetector
from src.edge.edge_runner import EdgeStats, run_edge
from src.edge.uploader import Uploader
from src.models import TelemetryRow, UploadRow

FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"
T0 = datetime(2019, 8, 29, 9, 14)


def _row(sec):
    return UploadRow(row_id=f"r{sec}", time=T0 + timedelta(seconds=sec), frame_no=sec, object_type="car",
                     colour="white", confidence=1.0, drone_lat=56.2, drone_lon=10.18, altitude_m=20,
                     heading_deg=0, pitch_deg=80)


def _tel(sec):
    return TelemetryRow(time=T0 + timedelta(seconds=sec), frame_no=sec, lat=56.2, lon=10.18, altitude_m=20,
                        heading_deg=0, pitch_deg=80, state="hovering")


def test_outage_queues_then_sends_everything_in_order():
    up = Uploader(outages=[(T0 + timedelta(seconds=2), T0 + timedelta(seconds=5))])
    sent = []
    for sec in range(8):
        sent += up.submit(T0 + timedelta(seconds=sec), [_row(sec)], [_tel(sec)], [])
    assert len(sent) == 5                                 # seconds 0, 1, then one late batch at 5, then 6, 7
    late = sent[2]
    assert [r.frame_no for r in late.rows] == [2, 3, 4, 5]
    assert [r.queued_seconds for r in late.rows] == [3.0, 2.0, 1.0, 0.0]
    assert sum(len(b.rows) for b in sent) == 8            # nothing lost
    assert up.rows_queued_total == 3 and up.max_delay_s == 3.0


def test_late_data_gives_the_same_result_as_no_outage(settings):
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    sc = session_config(SESSION)
    cam = CameraModel(1920, 1080, sc["hfov_deg"], 150)
    frames = list(ds.iter_frames(SESSION, pitch_deg=sc["pitch_deg"]))
    outage = [(frames[20].time, frames[60].time)]

    def chain(outages):
        stats = EdgeStats()
        batches = list(run_edge(frames, GroundTruthDetector(), ds, settings=settings, outages=outages, stats=stats))
        return run_chain(batches, settings, sc["reference_point"], cam), stats, batches

    normal, _, _ = chain([])
    delayed, stats, batches = chain(outage)
    assert stats.rows_queued > 0 and max(r.queued_seconds for b in batches for r in b.rows) > 5
    assert delayed.sightings == normal.sightings
    assert [e.model_dump() for e in delayed.events] == [e.model_dump() for e in normal.events]
