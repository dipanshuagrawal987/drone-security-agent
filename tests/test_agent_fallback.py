"""Q&A without an API key (offline mode), plus the AI loop with a FAKE model.

No test here ever calls the real Gemini API.
"""
import json

import pytest

from src.agent import qa_agent
from src.agent.investigator import investigate, run_investigations
from src.agent.llm import LLM, LLMResult
from src.agent.summary import one_sentence_summary


@pytest.fixture
def no_key_llm(tmp_path):
    return LLM(cache_dir=tmp_path / "cache", api_key="")


def ask(db, q, llm):
    out = qa_agent.answer(q, db, llm=llm)
    assert out["mode"] == "offline mode"
    assert out["tool_trace"], "offline answers must still show which tools were used"
    return out["answer"]


def test_what_objects(db, no_key_llm):
    a = ask(db, "What objects were in the video?", no_key_llm)
    assert a.startswith("8 object(s)")
    for oid in ("truck-blue-1", "car-white-2", "person-dark-1", "car-grey-1"):
        assert oid in a


def test_show_all_truck_events(db, no_key_llm):
    a = ask(db, "Show all truck events", no_key_llm)
    assert "Blue Ford F150 entered at main gate" in a and "Blue Ford F150 left from main gate" in a
    assert "car" not in a.lower().replace("blue ford f150", "")


def test_how_many_times_blue_truck(db, no_key_llm):
    a = ask(db, "How many times did the blue truck come in today?", no_key_llm)
    assert "2 times" in a and "truck-blue-1" in a


def test_what_happened_at(db, no_key_llm):
    a = ask(db, "What happened at 00:01?", no_key_llm)
    assert "person-dark-1" in a and "main gate" in a


def test_what_happened_between(db, no_key_llm):
    a = ask(db, "What happened between 22:00 and 22:40?", no_key_llm)
    assert "Blue Ford F150 entered at main gate, 22:07." in a


def test_critical_alerts(db, no_key_llm):
    a = ask(db, "What were the critical alerts?", no_key_llm)
    assert a.startswith("2 critical alert(s)")
    assert "restricted area" in a
    assert "Any alerts?" and "alert(s)" in ask(db, "Any alerts?", no_key_llm)


def test_gate_watched(db, no_key_llm):
    a = ask(db, "Was the main gate watched between 00:30 and 01:50?", no_key_llm)
    assert a.startswith("Not continuously")
    assert "-01:45" in a          # the recharge gap ends when the drone takes off again


# ---------------------------------------------------------------------------
# AI mode with a scripted fake model
# ---------------------------------------------------------------------------

class FakeLLM:
    available = True

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def generate(self, system, messages, tools=None, json_output=False):
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        return self.script.pop(0)


def test_ai_tool_loop_and_trace(db):
    fake = FakeLLM([
        LLMResult(function_calls=[{"name": "count_events",
                                   "args": {"object_type": "truck", "colour": "blue", "event_type": "IN"}}]),
        LLMResult(text="The Blue Ford F150 came in 2 times (19:33 and 22:07)."),
    ])
    out = qa_agent.answer("How many times did the blue truck come in?", db, llm=fake)
    assert out["mode"] == "AI agent"
    assert out["tool_trace"][0]["tool"] == "count_events"
    assert out["tool_trace"][0]["summary"] == "count = 2"
    # The tool result really went back to the model.
    tool_msg = fake.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["response"]["count"] == 2


def test_ai_unavailable_falls_back(db):
    class Broken(FakeLLM):
        def generate(self, *a, **k):
            from src.agent.llm import LLMUnavailable
            raise LLMUnavailable("429 rate limited")
    out = qa_agent.answer("Any alerts?", db, llm=Broken([]))
    assert out["mode"] == "offline mode" and "note" in out


def test_investigator_ai_and_fallback(db):
    alert = [a for a in db.alerts() if a.rule_id == "NIGHT_ENTRY" and a.object_id == "car-grey-1"][0]
    off = investigate(db, alert, force_offline=True)
    assert off["risk"] in ("low", "medium", "high")
    assert "unwatched" in off["recommended_action"] or "unwatched" in off["assessment"]
    assert any("unwatched" in e.lower() for e in off["evidence"])
    reply = {"assessment": "Grey car arrived unseen.", "risk": "high",
             "recommended_action": "Re-check zone with drone now.", "evidence": ["01:45 first seen"]}
    fake = FakeLLM([LLMResult(function_calls=[{"name": "get_coverage", "args": {"zone": "main_gate"}}]),
                    LLMResult(text="```json\n" + json.dumps(reply) + "\n```")])
    ai = investigate(db, alert, llm=fake)
    assert ai["mode"] == "AI agent" and ai["risk"] == "high" and ai["tool_trace"][0]["tool"] == "get_coverage"


def test_investigations_only_high_and_critical(db, tmp_path):
    n = run_investigations(db, force_offline=True, redo=True)
    alerts = db.alerts()
    assert n == sum(a.severity in ("high", "critical") for a in alerts)
    for a in alerts:
        assert (a.recommendation is not None) == (a.severity in ("high", "critical"))


def test_summary_is_one_sentence(db):
    s = one_sentence_summary(db, force_offline=True, refresh=True)
    assert s["mode"] == "offline mode"
    assert s["text"].startswith("Between 18:00 and ") and s["text"].count(". ") == 0
    fake = FakeLLM([LLMResult(text="A quiet night until a person entered the restricted area at 00:31. Extra.")])
    s2 = one_sentence_summary(db, llm=fake, refresh=True)
    assert s2["mode"] == "AI agent" and s2["text"].endswith("00:31.")


def test_llm_cache_is_used_without_api(tmp_path):
    llm = LLM(cache_dir=tmp_path, api_key="")
    msgs = [{"role": "user", "text": "hello"}]
    key = llm._key("sys", msgs, None)
    (tmp_path / f"{key}.json").write_text(json.dumps({"text": "cached answer", "function_calls": []}))
    res = llm.generate("sys", msgs)
    assert res.cached and res.text == "cached answer"
