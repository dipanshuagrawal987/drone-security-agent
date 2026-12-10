"""Shared test fixtures and safety guards.

The tests use only the small real-data fixture in tests/fixtures/auair_mini/
(100 AU-AIR frames, 2 MB) and hand-built inputs. Two guards apply to every test:
  * opening the real 2.3 GB AU-AIR zips FAILS (BUILD_SPEC_V2 Section 8);
  * no Gemini key is visible, so no test can make a real AI call (llm.py is
    replaced by fakes where AI mode is tested).
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from src.config import get_settings

REAL_ZIPS = {"auair2019data.zip", "auair2019annotations.zip"}
FIX = Path(__file__).parent / "fixtures" / "auair_mini"
SESSION = "20190829091111"


class _GuardedZipFile(zipfile.ZipFile):
    def __init__(self, file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).name in REAL_ZIPS:
            raise RuntimeError(f"tests must not open the real AU-AIR dataset ({Path(file).name}); "
                               "use tests/fixtures/auair_mini")
        super().__init__(file, *args, **kwargs)


@pytest.fixture(scope="session", autouse=True)
def no_real_dataset_and_no_ai():
    import src.agent.llm as llm
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(zipfile, "ZipFile", _GuardedZipFile)
        mp.delenv("GEMINI_API_KEY", raising=False)
        mp.setattr(llm, "_read_api_key", lambda: None)
        mp.setattr(llm, "_LLM", None)
        yield


@pytest.fixture(scope="session")
def settings():
    return get_settings()


class HalfSizeLabels:
    """A stand-in 'YOLO' for tests: every label shrunk to half size around its centre
    (tight boxes inside loose labels). It looks the labels up by image name, so it
    works on frames read WITHOUT annotations, like Stage B."""
    name = "half_size_labels"
    needs_image = False

    def __init__(self, ds):
        self.lookup = {f.image_name: f.gt_boxes for f in ds.iter_frames(SESSION)}

    def detect(self, frame, image=None):
        from src.edge.class_mapping import map_auair
        from src.models import Box, Detection
        out = []
        for g in self.lookup[frame.image_name]:
            t = map_auair(g.category)
            if t:
                b = g.box
                out.append(Detection(type=t, confidence=0.9,
                                     box=Box(x=b.x + b.w / 4, y=b.y + b.h / 4, w=b.w / 2, h=b.h / 2)))
        return out


class LabelsAsDetector:
    """Stand-in 'YOLO' for tests: the fixture's labelled boxes for each image, found by
    image name, so it works on frames read WITHOUT annotations (folder runs, Stage B)."""
    name, needs_image, weights, device_note = "yolo-standin", True, "standin.pt", "test"

    def __init__(self):
        from src.edge.auair_source import AuairDataset
        from src.edge.class_mapping import map_auair
        ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
        self.lookup = {f.image_name: [(map_auair(g.category), g.box) for g in f.gt_boxes]
                       for f in ds.iter_frames(SESSION)}

    def detect(self, frame, image=None):
        # Labels are in the original 1920 px frame; like a real detector, report boxes in the
        # pixels of the image actually read (the fixture stores 640 px copies).
        from src.models import Box, Detection
        assert image is not None and frame.gt_boxes is None
        s = image.shape[1] / 1920.0
        return [Detection(type=t, confidence=0.8, box=Box(x=b.x * s, y=b.y * s, w=b.w * s, h=b.h * s))
                for t, b in self.lookup[frame.image_name] if t]


def make_folder_input(tmp: Path, n: int | None = None) -> tuple[Path, Path]:
    """frames/ + telemetry.csv from the fixture, like scripts/export_test_input.py makes."""
    from src.edge.auair_source import AuairDataset
    from src.edge.telemetry_csv import TelemetryRecord, write_telemetry
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    frames_dir = tmp / "frames"
    frames_dir.mkdir(parents=True)
    recs = []
    for f in ds.iter_frames(SESSION, end_index=n, with_annotations=False):
        (frames_dir / f.image_name).write_bytes(ds.read_image_bytes(f.image_name))
        t = f.telemetry
        recs.append(TelemetryRecord(f.image_name, f.time, t.lat, t.lon, t.altitude_m, t.heading_deg))
    write_telemetry(tmp / "telemetry.csv", recs, include_pitch=False)
    return frames_dir, tmp / "telemetry.csv"


@pytest.fixture(scope="session")
def fixture_runs(settings, tmp_path_factory) -> Path:
    """A complete runs folder from the fixture, like data/runs/ but tiny: Stage A, a fake
    Stage B, the comparison, and the offline alert recommendations and summaries."""
    from src.agent.investigator import run_investigations
    from src.agent.summary import one_sentence_summary
    from src.cloud.compare import write_comparison
    from src.cloud.pipeline import run_session
    from src.config import session_config
    from src.edge.auair_source import AuairDataset

    base = tmp_path_factory.mktemp("runs_fixture")
    ds = AuairDataset(annotations=FIX / "annotations.json", images=FIX / "images")
    for stage, det in (("A", None), ("B", HalfSizeLabels(ds))):
        db, _ = run_session(SESSION, stage, settings, ds, out_base=base, detector=det)
        run_investigations(db, force_offline=True)
        one_sentence_summary(db, force_offline=True, refresh=True)
        db.close()
    write_comparison(SESSION, base, session_config(SESSION))
    return base


@pytest.fixture()
def fixture_db(fixture_runs):
    from src.cloud.db import CloudDB
    db = CloudDB(fixture_runs / SESSION / "A_annotated" / "cloud.db")
    yield db
    db.close()
