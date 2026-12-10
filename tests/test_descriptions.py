"""Gemini descriptions on the laptop (BUILD_SPEC_V3 Section 5), with a fake model: no real AI calls."""
import json
from datetime import datetime, timedelta

import pytest

from conftest import LabelsAsDetector, make_folder_input
from src.agent.describe import PENDING, describe_run, new_detection_counts, select_keyframes
from src.agent.llm import LLMResult, LLMUnavailable
from src.cloud.uploads import descriptions_by_object
from src.edge.folder_run import sense, validate
from src.models import Box, UploadRow

T0 = datetime(2019, 8, 29, 9, 20)


def row(frame, sec, typ="car", k=0):
    return UploadRow(row_id=f"r-{frame}-{k}", time=T0 + timedelta(seconds=sec), frame_no=frame, object_type=typ,
                     colour="white", confidence=0.8, drone_lat=56.2, drone_lon=10.18, altitude_m=20,
                     heading_deg=0, pitch_deg=80, box=Box(x=10 * k, y=10, w=40 + k, h=20))


# -- keyframe selection ---------------------------------------------------------------
def test_new_detections_are_counted_against_the_previous_second():
    rows = [row(0, 0.0), row(1, 0.2), row(2, 0.4), row(2, 0.4, k=1),      # a second car appears at frame 2
            row(3, 0.6), row(3, 0.6, k=1), row(4, 0.8, "person")]          # a person appears at frame 4
    new = new_detection_counts(rows)
    assert new == {0: 1, 1: 0, 2: 1, 3: 0, 4: 1}


def test_keyframes_are_capped_and_spread_across_the_run():
    rows = []
    for f in range(100):                                    # a new car every 5 frames over 20 s
        rows += [row(f, f * 0.2, k=k) for k in range(f // 5 + 1)]
    kf = select_keyframes(rows, 8)
    assert len(kf) == 8 and kf == sorted(kf)
    assert all(f % 5 == 0 for f in kf)                       # only frames where something new appears
    assert kf[-1] - kf[0] >= 80                              # spread over the run, not bunched at the start
    assert select_keyframes(rows, 3) == sorted(select_keyframes(rows, 3)) and len(select_keyframes(rows, 3)) == 3
    assert select_keyframes([], 8) == [] and select_keyframes(rows, 0) == []


# -- the run package with a fake Gemini ---------------------------------------------------
class FakeGemini:
    available, max_wait_s = True, 10

    def __init__(self, fail_after=None):
        self.calls, self.fail_after = 0, fail_after

    def generate(self, system, messages, tools=None, json_output=False):
        assert json_output and messages[0]["images"] and messages[0]["images"][0][:2] == b"\xff\xd8"   # a JPEG
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise LLMUnavailable("429 per day quota")
        self.calls += 1
        numbers = [line.split(":")[0] for line in messages[0]["text"].splitlines()[1:]]
        return LLMResult(text=json.dumps({"items": [{"n": int(n), "text": f"thing {n} parked"} for n in numbers]}),
                         model="fake-flash")


@pytest.fixture()
def package(tmp_path, settings):
    frames_dir, csv = make_folder_input(tmp_path / "in", n=40)
    tel = validate(frames_dir, csv, show=False)
    pkg = tmp_path / "uploads" / "run1"
    sensed = sense(frames_dir, tel, pkg, settings, detector=LabelsAsDetector(), show=False)
    return pkg, frames_dir, sensed


def test_descriptions_written_with_a_working_model(package, settings):
    pkg, frames_dir, _ = package
    llm = FakeGemini()
    info = describe_run(pkg, settings, frames_dir=frames_dir, llm=llm, show=False)
    d = json.loads((pkg / "descriptions.json").read_text(encoding="utf-8"))
    assert 0 < llm.calls == info["calls"] == len(d["keyframes"]) <= settings["describe"]["max_calls"]
    assert info["pending"] == 0 and info["described"] == len(d["descriptions"]) > 0
    first = d["descriptions"][0]
    assert set(first) == {"row_id", "frame_no", "time", "text", "model"} and first["model"] == "fake-flash"
    for kf in d["keyframes"]:
        assert (pkg / "keyframes" / kf["file"]).exists()
        assert len(kf["numbers"]) <= settings["describe"]["max_detections_per_keyframe"]
    assert all((pkg / "crops" / f"{x['row_id']}.jpg").exists() for x in d["descriptions"])


def test_pending_when_the_model_fails_and_retry_fills_them(package, settings):
    pkg, frames_dir, _ = package
    info = describe_run(pkg, settings, frames_dir=frames_dir, llm=FakeGemini(fail_after=1), show=False)
    assert info["pending"] > 0 and info["described"] > 0 and "quota" in info["problem"]
    d = json.loads((pkg / "descriptions.json").read_text(encoding="utf-8"))
    assert any(x["text"] == PENDING and x["model"] is None for x in d["descriptions"])
    # --describe-only later: works from the package alone (no frames folder needed)
    llm = FakeGemini()
    info2 = describe_run(pkg, settings, frames_dir=None, llm=llm, show=False)
    assert info2["pending"] == 0 and llm.calls == len(d["keyframes"]) - 1      # only the unfinished keyframes


def test_no_key_marks_everything_pending(package, settings):
    pkg, frames_dir, _ = package

    class NoKey:
        available = False

    info = describe_run(pkg, settings, frames_dir=frames_dir, llm=NoKey(), show=False)
    assert info["described"] == 0 and info["pending"] > 0 and "no Gemini key" in info["problem"]


def test_unreadable_answer_leaves_that_keyframe_pending(package, settings):
    pkg, frames_dir, _ = package

    class Garbled(FakeGemini):
        def generate(self, *a, **kw):
            self.calls += 1
            return LLMResult(text="I see some cars.", model="fake")

    info = describe_run(pkg, settings, frames_dir=frames_dir, llm=Garbled(), show=False)
    assert info["described"] == 0 and info["pending"] > 0 and info["problem"] is None


def test_row_id_to_object_mapping():
    desc = [{"row_id": "a", "time": "2", "text": "white car parked"},
            {"row_id": "b", "time": "1", "text": "white car parked by the door"},
            {"row_id": "c", "time": "3", "text": "person walking"},
            {"row_id": "d", "time": "4", "text": "not placed on the ground"}]
    m = descriptions_by_object(desc, {"a": "car-white-1", "b": "car-white-1", "c": "person-dark-1"})
    assert list(m) == ["car-white-1", "person-dark-1"]
    assert [x["text"] for x in m["car-white-1"]] == ["white car parked by the door", "white car parked"]
    assert all(x["object_id"] == "person-dark-1" for x in m["person-dark-1"])
