"""The two-page dashboard runs on the fixture runs (Streamlit's own AppTest; no browser, no AI)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.config

APP = str(Path(__file__).resolve().parents[1] / "src" / "app" / "streamlit_app.py")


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
    assert [r.value for r in app.sidebar.radio] == ["Data log", "A"]
    assert app.sidebar.radio[1].options == ["A: annotated boxes", "B: YOLO detections"]


def test_filters_and_stage_switch_run_without_errors(app):
    by_label = lambda items, label: next(w for w in items if w.label == label)   # noqa: E731
    by_label(app.multiselect, "Object type").set_value(["car"]).run()
    assert not app.exception
    by_label(app.multiselect, "Event type").set_value(["STOPPED"]).run()
    by_label(app.selectbox, "Moving / stopped").set_value("stopped").run()
    assert not app.exception
    app.sidebar.radio[1].set_value("B").run()
    assert not app.exception
    assert app.header[0].value == "Data log: 20190829091111, B: YOLO detections"


def test_one_click_truck_lookup(app):
    btn = next(b for b in app.button if b.label == "Show all car events")
    btn.click().run()
    assert not app.exception
    assert any("All car events" in m.value for m in app.markdown)


def test_chatbot_page_answers_offline_with_a_trace(app):
    app.sidebar.radio[0].set_value("Chatbot").run()
    assert app.header[0].value == "Chatbot: 20190829091111, A: annotated boxes"
    assert any("offline mode" in m.value for m in app.markdown)
    btn = next(b for b in app.button if b.label == "Any alerts? Why?")
    btn.click().run()
    assert not app.exception
    assert len(app.chat_message) == 2
    assert any(e.label == "How the agent got this" for e in app.expander)
    app.chat_input[0].set_value("Which person stood still the longest?").run()
    assert not app.exception and len(app.chat_message) == 4
