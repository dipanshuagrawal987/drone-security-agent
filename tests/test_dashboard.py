"""The two-page dashboard runs on the fixture runs (Streamlit's own AppTest; no browser, no AI)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.config

APP = str(Path(__file__).resolve().parents[1] / "src" / "app" / "streamlit_app.py")


def radio(app, label):
    return next(r for r in app.sidebar.radio if r.label == label)


@pytest.fixture()
def app(fixture_runs, monkeypatch):
    monkeypatch.setattr(src.config, "RUNS_DIR", fixture_runs)      # never the committed data/runs/
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def test_data_log_page_has_all_sections(app):
    headers = [h.value for h in app.header] + [h.value for h in app.subheader]
    assert headers[0] == "Data log: 20190829091111, A: annotated boxes"
    for section in ("Event log", "Alerts", "Sightings log (raw stored data)", "Frame lookup",
                    "Download (current filters)"):
        assert section in headers
    sidebar_text = " ".join(m.value for m in app.sidebar.info)
    assert "public roads" in sidebar_text and "flight start point" in sidebar_text
    assert [r.value for r in app.sidebar.radio] == ["Data log", "AU-AIR reference runs", "A"]
    assert radio(app, "Stage").options == ["A: annotated boxes", "B: YOLO detections"]


def test_filters_and_stage_switch_run_without_errors(app):
    by_label = lambda items, label: next(w for w in items if w.label == label)   # noqa: E731
    by_label(app.multiselect, "Object type").set_value(["car"]).run()
    assert not app.exception
    by_label(app.multiselect, "Event type").set_value(["STOPPED"]).run()
    by_label(app.selectbox, "Moving / stopped").set_value("stopped").run()
    assert not app.exception
    radio(app, "Stage").set_value("B").run()
    assert not app.exception
    assert app.header[0].value == "Data log: 20190829091111, B: YOLO detections"


def test_one_click_truck_lookup(app):
    btn = next(b for b in app.button if b.label == "Show all car events")
    btn.click().run()
    assert not app.exception
    assert any("All car events" in m.value for m in app.markdown)


def test_chatbot_page_answers_offline_with_a_trace(app):
    radio(app, "Page").set_value("Chatbot").run()
    assert app.header[0].value == "Chatbot: 20190829091111, A: annotated boxes"
    assert any("offline mode" in m.value for m in app.markdown)
    btn = next(b for b in app.button if b.label == "Any alerts? Why?")
    btn.click().run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert any(e.label == "How the agent got this" for e in app.expander)
    app.chat_input[0].set_value("Which person stood still the longest?").run()
    assert not app.exception and len(app.chat_message) == 4


# -- uploaded runs (BUILD_SPEC_V3) ----------------------------------------------------------
@pytest.fixture(scope="module")
def uploads_dir(tmp_path_factory, settings):
    """A data/uploads/ folder with one run made from the fixture (stand-in YOLO, fake Gemini)."""
    import json as _json
    from conftest import LabelsAsDetector, make_folder_input
    from src.agent.describe import describe_run
    from src.agent.llm import LLMResult
    from src.edge.folder_run import sense, validate, write_manifest

    class FakeGemini:
        available, max_wait_s = True, 10

        def generate(self, system, messages, tools=None, json_output=False):
            nums = [ln.split(":")[0] for ln in messages[0]["text"].splitlines()[1:]]
            return LLMResult(text=_json.dumps({"items": [{"n": int(n), "text": "white car parked"} for n in nums]}),
                             model="fake")

    tmp = tmp_path_factory.mktemp("uploads_app")
    frames_dir, csv = make_folder_input(tmp / "in", n=60)
    tel = validate(frames_dir, csv, show=False)
    pkg = tmp / "uploads" / "demo_upload"
    sensed = sense(frames_dir, tel, pkg, settings, detector=LabelsAsDetector(), show=False)
    info = describe_run(pkg, settings, frames_dir=frames_dir, llm=FakeGemini(), show=False)
    write_manifest(pkg, "demo_upload", frames_dir, csv, tel, sensed, info)
    return tmp / "uploads"


@pytest.fixture()
def upload_app(fixture_runs, uploads_dir, monkeypatch):
    import src.cloud.uploads as uploads
    monkeypatch.setattr(src.config, "RUNS_DIR", fixture_runs)
    monkeypatch.setattr(uploads, "UPLOADS_DIR", uploads_dir)
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    radio(at, "Runs").set_value("Uploaded runs").run()
    assert not at.exception, at.exception
    return at


def test_uploaded_run_is_reasoned_and_shown(upload_app):
    app = upload_app
    assert app.header[0].value == "Data log: demo_upload (uploaded run)"
    assert any("Reasoned by this dashboard" in s.value for s in app.success)
    assert any(e.label.startswith("Run details") for e in app.expander)
    subs = [h.value for h in app.subheader]
    assert "Object descriptions (Gemini)" in subs and "Event log" in subs
    assert any("Gemini: white car parked" in m.value for m in app.markdown)            # in the event log
    assert any("Check for new runs" == b.label for b in app.button)


def test_uploaded_run_investigator_button_and_chatbot(upload_app):
    app = upload_app
    asks = [b for b in app.button if b.label == "Ask the investigator"]
    if asks:                                                    # only when the run has high/critical alerts
        asks[0].click().run()
        assert not app.exception
        assert any(e.label.startswith("Investigator's recommendation") for e in app.expander)
    radio(app, "Page").set_value("Chatbot").run()
    btn = next(b for b in app.button if b.label == "What did Gemini say about the objects?")
    btn.click().run()
    assert not app.exception
    assert "Gemini described" in app.chat_message[1].markdown[0].value
