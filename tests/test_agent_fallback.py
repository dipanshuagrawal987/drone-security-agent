"""Agents without real AI calls: the suggested questions in offline mode, the AI loop with a
fake model, falling back when the AI fails, the investigator and the summary."""
import json

import pytest

from src.agent import qa_agent
from src.agent.investigator import investigate, run_investigations
from src.agent.llm import LLM, LLMResult, LLMUnavailable
from src.agent.summary import fallback_summary, one_sentence_summary


class FakeLLM:
    """Plays back a script of model turns; records what it was asked."""
    available = True

    def __init__(self, turns):
        self.turns, self.calls = list(turns), []

    def generate(self, system, messages, tools=None, json_output=False):
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


class NoKey:
    available = False


def test_real_llm_has_no_key_in_tests():
    assert LLM().available is False                   # conftest hides any key: no real Gemini calls


def test_suggested_questions_adapt_to_the_flight(fixture_db):
    qs = qa_agent.suggested_questions(fixture_db)
    assert len(qs) == 8
    assert "What happened between 09:18:10 and 09:18:16?" in qs   # 19.8 s fixture: times with seconds
    assert any(q.startswith("Which vehicles came towards the start point after 09:18:") for q in qs)


EXPECT_TOOL = {
    "What objects were seen in this flight?": "list_objects",
    "Show all truck events": "get_events",
    "Any alerts? Why?": "get_alerts",
    "Which person stood still the longest?": "get_events",
    "How accurate was YOLO compared with the annotations?": "compare_stages",
}


def test_every_suggested_question_answers_offline(fixture_db):
    for q in qa_agent.suggested_questions(fixture_db):
        r = qa_agent.answer(q, fixture_db, llm=NoKey())
        assert r["mode"] == "offline mode" and r["answer"] and r["tool_trace"], q
        assert "In offline mode I can answer" not in r["answer"], q        # recognised, not the help text
        if q in EXPECT_TOOL:
            assert r["tool_trace"][0]["tool"] == EXPECT_TOOL[q], q
        if q.startswith("What happened between"):
            assert [s["tool"] for s in r["tool_trace"]] == ["get_events", "get_alerts", "get_coverage"]
        if q.startswith("How many times"):
            assert r["tool_trace"][0]["args"]["event_type"] == "APPEARED"
        if q.startswith("Which vehicles came towards"):
            assert r["tool_trace"][0]["args"]["event_type"] == "APPROACHING"
            assert r["tool_trace"][0]["args"]["object_type"] == "vehicle"


def test_offline_answers_match_the_data(fixture_db):
    n_ids = len(fixture_db.object_ids())
    r = qa_agent.answer("What objects were seen in this flight?", fixture_db, llm=NoKey())
    assert r["answer"].startswith(f"{n_ids} object IDs")
    r = qa_agent.answer("Any alerts? Why?", fixture_db, llm=NoKey())
    n_al = len(fixture_db.alerts())
    assert r["answer"].startswith(f"{n_al} alert") and "Why:" in r["answer"]
    r = qa_agent.answer("How accurate was YOLO compared with the annotations?", fixture_db, llm=NoKey())
    assert "found" in r["answer"] and "%" in r["answer"]
    r = qa_agent.answer("Show all bus events", fixture_db, llm=NoKey())
    assert r["answer"] == "No events were recorded for bus."


def test_ai_mode_calls_tools_then_answers(fixture_db):
    llm = FakeLLM([LLMResult(function_calls=[{"name": "list_objects", "args": {"object_type": "car"}}], raw={}),
                   LLMResult(text="Three cars were seen.")])
    r = qa_agent.answer("Which cars were seen?", fixture_db, llm=llm)
    assert r == {"answer": "Three cars were seen.", "mode": "AI agent",
                 "tool_trace": [{"tool": "list_objects", "args": {"object_type": "car"},
                                 "summary": r["tool_trace"][0]["summary"]}]}
    sys = llm.calls[0]["system"]
    assert "public roads" in sys and "NO zones" in sys and "A: annotated boxes" in sys
    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["response"]["total_count"] >= 1


def test_ai_failure_falls_back_to_offline(fixture_db):
    r = qa_agent.answer("Any alerts? Why?", fixture_db, llm=FakeLLM([LLMUnavailable("rate limited")]))
    assert r["mode"] == "offline mode" and "rate limited" in r["note"]


def test_tool_call_budget_is_enforced(fixture_db):
    calls = [LLMResult(function_calls=[{"name": "flight_overview", "args": {}}], raw={}) for _ in range(6)]
    llm = FakeLLM(calls + [LLMResult(text="done")])
    r = qa_agent.answer("Tell me everything", fixture_db, llm=llm)
    assert r["answer"] == "done" and len(r["tool_trace"]) == 6
    assert llm.calls[-1]["tools"] is None                              # 7th turn: no more tools offered


def test_investigator_offline_and_ai(fixture_db):
    alert = fixture_db.alerts(severity=["high", "critical"])[0]
    off = investigate(fixture_db, alert, llm=NoKey())
    assert off["mode"] == "offline mode" and off["risk"] in ("low", "medium", "high")
    assert off["evidence"][0].startswith(alert.t.strftime("%H:%M:%S"))
    good = json.dumps({"assessment": "A passer-by.", "risk": "LOW", "recommended_action": "no action needed",
                       "evidence": ["09:18:10 seen once"]})
    ai = investigate(fixture_db, alert, llm=FakeLLM([LLMResult(text=f"Here you go: {good}")]))
    assert ai["mode"] == "AI agent" and ai["risk"] == "low"
    bad = investigate(fixture_db, alert, llm=FakeLLM([LLMResult(text="I think it is fine")]))
    assert bad["mode"] == "offline mode"                               # invalid JSON -> offline template


def test_investigations_only_for_serious_alerts(fixture_db):
    assert run_investigations(fixture_db, llm=NoKey()) == 0             # already done when the run was made
    n_serious = len(fixture_db.alerts(severity=["high", "critical"]))
    assert run_investigations(fixture_db, llm=NoKey(), redo=True) == n_serious      # all offline so far: redone
    assert run_investigations(fixture_db, llm=NoKey(), force=True) == n_serious
    low = [a for a in fixture_db.alerts() if a.severity not in ("high", "critical")]
    assert all(a.recommendation is None for a in low)


def test_summary(fixture_db):
    text = fallback_summary(fixture_db)
    assert text.startswith("Between 09:18 and 09:18 the drone logged") and text.endswith(".")
    ai = one_sentence_summary(fixture_db, llm=FakeLLM([LLMResult(text="A quiet flight. Second sentence.")]),
                              refresh=True)
    assert ai == {"text": "A quiet flight.", "mode": "AI agent"}
    assert one_sentence_summary(fixture_db, llm=NoKey()) == ai                 # cached in the database
    one_sentence_summary(fixture_db, llm=NoKey(), refresh=True)              # restore the offline one
