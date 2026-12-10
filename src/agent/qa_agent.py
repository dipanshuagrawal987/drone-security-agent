"""Owner Q&A agent: answers questions about the night using the tools.

AI mode (Gemini, function calling):
  1. The model reads the question and decides which tools to call.
  2. Our code runs those tools and hands back the JSON results.
  3. Repeat until the model writes an answer (max `agent.max_tool_calls`).
Every call is recorded in `tool_trace`, which the dashboard shows under
"How the agent got this", so it is clear WHERE each fact came from.

Offline mode (no API key, or rate-limited): a small keyword/regex router
recognises the common questions, calls the SAME tools directly and fills in
answer templates. The UI labels which mode answered.
"""
from __future__ import annotations

import re
from typing import Any

from src.agent.llm import LLMUnavailable, get_llm
from src.agent.tools import TOOL_SPECS, AgentTools, run_tool, summarise_result
from src.cloud.formatting import display_name
from src.models import OBJECT_TYPES

# The agent's instructions. Short and strict on purpose: it must only report
# what the tools returned, and be honest about gaps in what the drone saw.
SYSTEM_PROMPT = """You are the security analyst for a single property patrolled by a drone.
You answer the owner's questions about what the drone saw during the night.

Rules:
- Answer ONLY from tool results. Call tools to look things up; never guess or invent objects, times or events.
- Always give times (HH:MM).
- If an event is marked inferred, say it was not observed directly and give its time window.
- If the relevant area was not being watched, say so plainly (use get_coverage when it matters).
- Use the friendly names from the tools (e.g. "Blue Ford F150"), and mention the object ID in brackets when useful.
- Keep answers short: a few sentences or a short bullet list.
- If the tools return nothing relevant, say that nothing was recorded."""

COLOURS = ("white", "black", "grey", "gray", "red", "blue", "green", "yellow", "dark", "light")
_TIME = r"(\d{1,2}:\d{2})"


class Trace:
    """Collects the tool calls made while answering (shown in the UI)."""

    def __init__(self, tools: AgentTools):
        self.tools = tools
        self.steps: list[dict] = []

    def call(self, name: str, args: dict | None = None) -> dict:
        result = run_tool(self.tools, name, args or {})
        self.steps.append({"tool": name, "args": args or {}, "summary": summarise_result(result)})
        return result


# ---------------------------------------------------------------------------
# AI mode
# ---------------------------------------------------------------------------

def _ai_answer(question: str, tools: AgentTools, history: list[dict] | None, llm) -> dict:
    max_calls = int(tools.s["agent"]["max_tool_calls"])
    trace = Trace(tools)
    messages: list[dict] = []
    for h in (history or [])[-6:]:                     # a little chat memory
        role = "user" if h["role"] == "user" else "model"
        messages.append({"role": role, "text": h["content"]} if role == "user"
                        else {"role": "model", "text": h["content"]})
    messages.append({"role": "user", "text": question})
    calls = 0
    while True:
        allow_tools = calls < max_calls
        res = llm.generate(SYSTEM_PROMPT if allow_tools else
                           SYSTEM_PROMPT + "\nYou have used all your tool calls: answer now.",
                           messages, TOOL_SPECS if allow_tools else None)
        if res.function_calls and allow_tools:
            messages.append({"role": "model", "raw": res.raw,
                             "text": "", "calls": res.function_calls})
            for fc in res.function_calls:
                calls += 1
                result = trace.call(fc["name"], fc.get("args"))
                messages.append({"role": "tool", "name": fc["name"], "response": result})
            continue
        answer = (res.text or "").strip() or "I could not find an answer in the recorded data."
        return {"answer": answer, "tool_trace": trace.steps, "mode": "AI agent"}


# ---------------------------------------------------------------------------
# Offline mode: keyword router
# ---------------------------------------------------------------------------

def _find_type(q: str) -> str | None:
    for word in re.findall(r"[a-z]+", q):
        w = word[:-1] if word.endswith("s") and word[:-1] in OBJECT_TYPES else word
        if w in OBJECT_TYPES:
            return w
        if word in ("people", "persons", "intruder", "intruders"):
            return "person"
        if word in ("lorry", "pickup"):
            return "truck"
    return None


def _find_colour(q: str) -> str | None:
    for word in re.findall(r"[a-z]+", q):
        if word in COLOURS:
            return "grey" if word == "gray" else word
    return None


def _zone_from(q: str) -> str:
    for key, zone in (("restricted", "restricted"), ("warehouse", "restricted"), ("storage", "restricted"),
                      ("driveway", "driveway"), ("parking", "parking"), ("garage", "garage"),
                      ("back yard", "back_yard"), ("backyard", "back_yard"), ("road", "outside"),
                      ("gate", "main_gate")):
        if key in q:
            return zone
    return "main_gate"


def _fmt_time(iso: str | None) -> str:
    return iso[11:16] if iso else "?"


def _offline_answer(question: str, tools: AgentTools) -> dict:
    q = question.lower().strip()
    tr = Trace(tools)
    times = re.findall(_TIME, q)
    otype, colour = _find_type(q), _find_colour(q)

    def done(text: str) -> dict:
        return {"answer": text, "tool_trace": tr.steps, "mode": "offline mode"}

    # 1. "Was the main gate watched between 00:30 and 01:50?"
    if re.search(r"\b(watch|watched|covered|coverage|monitored|unwatched|blind)\b", q):
        zone = _zone_from(q)
        args = {"zone": zone}
        if len(times) >= 2:
            args.update(start=times[0], end=times[1])
        r = tr.call("get_coverage", args)
        if "error" in r:
            return done(f"Sorry, I could not check coverage: {r['error']}")
        span = f"between {_fmt_time(r['start'])} and {_fmt_time(r['end'])}"
        label = zone.replace("_", " ")
        if r["watched_continuously"]:
            return done(f"Yes. The {label} was watched continuously {span}.")
        gaps = "; ".join(f"{_fmt_time(g['start'])}-{_fmt_time(g['end'])} ({g['minutes']:.0f} min)"
                         for g in r["gaps"][:6])
        more = f" (+{r['total_count'] - 6} more)" if r["total_count"] > 6 else ""
        return done(f"Not continuously. The {label} was watched {r['percent_watched']}% of the time "
                    f"{span}. Unwatched: {gaps}{more}.")

    # 2. "How many times did the blue truck come in today?"
    if re.search(r"how many times|how often|number of times", q):
        args = {"event_type": "OUT" if re.search(r"\b(leave|left|go out|exit)", q) else "IN"}
        if otype:
            args["object_type"] = otype
        if colour:
            args["colour"] = colour
        r = tr.call("count_events", args)
        what = " ".join(x for x in (colour, otype or "object") if x)
        verb = "came in" if args["event_type"] == "IN" else "left"
        if r["count"] == 0:
            return done(f"No record of a {what} that {verb}.")
        ev = tr.call("get_events", args)
        times_txt = ", ".join(_fmt_time(e["time"]) + (" (inferred)" if e["inferred"] else "")
                              for e in ev["events"])
        names = ", ".join(f"{b['name']} ({b['object_id']})" for b in r["by_object"])
        n = r["count"]
        return done(f"The {what} {verb} {n} time{'s' if n != 1 else ''}: {times_txt}. [{names}]")

    # 3. "Show all truck events"
    if "event" in q and ("show" in q or "list" in q or "all" in q or otype):
        args = {}
        if otype:
            args["object_type"] = otype
        if colour:
            args["colour"] = colour
        r = tr.call("get_events", args)
        if not r["events"]:
            return done("No matching events were recorded.")
        lines = "\n".join(f"- {e['text']}" for e in r["events"])
        extra = f"\n(showing {r['returned']} of {r['total_count']})" if r["truncated"] else ""
        return done(f"{r['total_count']} event(s):\n{lines}{extra}")

    # 4. "Any alerts?" / "What were the critical alerts?"
    if "alert" in q or "alarm" in q:
        sev = next((s for s in ("critical", "high", "medium", "low", "info") if s in q), None)
        r = tr.call("get_alerts", {"severity": sev} if sev else {})
        if not r["alerts"]:
            return done(f"No {sev + ' ' if sev else ''}alerts were raised.")
        lines = "\n".join(f"- [{a['severity'].upper()}] {a['message']}" for a in r["alerts"])
        return done(f"{r['total_count']} {sev + ' ' if sev else ''}alert(s):\n{lines}")

    # 5. "What happened at 00:01?" / "What happened between 22:00 and 23:00?"
    if times and re.search(r"happen|going on|see|seen|at|between", q):
        if len(times) >= 2:
            start, end = times[0], times[1]
            ev = tr.call("get_events", {"start": start, "end": end})
            al = tr.call("get_alerts", {"start": start, "end": end})
            cov = tr.call("get_coverage", {"zone": "main_gate", "start": start, "end": end})
            parts = [f"Between {start} and {end}:"]
            parts += [f"- {e['text']}" for e in ev["events"]] or ["- No events recorded."]
            parts += [f"- ALERT [{a['severity']}] {a['message']}" for a in al["alerts"]]
            if "percent_watched" in cov:
                parts.append(f"(Main gate watched {cov['percent_watched']}% of this period.)")
            return done("\n".join(parts))
        t = times[0]
        from datetime import timedelta
        base = tools.parse_time(t)
        fr = tr.call("describe_frame", {"time": t})
        minute = tr.call("frames", {"start": t, "end": t})          # every frame in that minute
        seen = sorted({o for f in minute["frames"] for o in f["objects"]})
        win = {"start": (base - timedelta(minutes=5)).isoformat(),
               "end": (base + timedelta(minutes=5)).isoformat()}
        ev = tr.call("get_events", win)
        al = tr.call("get_alerts", win)
        parts = [f"Around {t}: {fr['description']}"]
        if minute["total_count"] == 0:
            parts.append("- The drone recorded no frames in that minute (docked or not flying).")
        elif seen:
            parts.append(f"- Objects seen during {t}: " + ", ".join(seen) + ".")
        for e in ev["events"]:
            if e["type"] in ("PARKED", "LOITER") and e["time"] < win["start"].replace("T", " "):
                parts.append(f"- Ongoing: {e['text']}")
            else:
                parts.append(f"- {e['text']}")
        parts += [f"- ALERT [{a['severity']}] {a['message']}" for a in al["alerts"]]
        return done("\n".join(parts))

    # 6. "What objects were in the video?"
    if re.search(r"object|vehicle|who|what (did|was|were)|seen|in the video|summary|overview", q):
        args = {}
        if otype:
            args["object_type"] = otype
        if colour:
            args["colour"] = colour
        r = tr.call("list_objects", args)
        if not r["objects"]:
            return done("No matching objects were recorded.")
        lines = "\n".join(
            f"- {o['name']} ({o['object_id']}): seen {_fmt_time(o['first_seen'])}-{_fmt_time(o['last_seen'])}"
            f" in {', '.join(o['zones_seen'][:3])}; entered {o['in_events']}x, left {o['out_events']}x"
            for o in r["objects"])
        return done(f"{r['total_count']} object(s) were seen:\n{lines}")

    return done("In offline mode I can answer questions like:\n"
                "- What objects were in the video?\n- Show all truck events\n"
                "- How many times did the blue truck come in today?\n"
                "- What happened at 00:01? / What happened between 22:00 and 23:00?\n"
                "- Any alerts? / What were the critical alerts?\n"
                "- Was the main gate watched between 00:30 and 01:50?")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

SUGGESTED_QUESTIONS = [
    "What objects were in the video?",
    "Show all truck events",
    "How many times did the blue truck come in today?",
    "What happened at 00:01?",
    "What were the critical alerts?",
    "Was the main gate watched between 00:30 and 01:50?",
]


def answer(question: str, db, history: list[dict] | None = None, force_offline: bool = False,
           llm: Any = None) -> dict:
    """Returns {"answer": str, "tool_trace": [...], "mode": "AI agent" | "offline mode"}."""
    tools = AgentTools(db)
    llm = llm or get_llm()
    if not force_offline and getattr(llm, "available", False):
        try:
            return _ai_answer(question, tools, history, llm)
        except LLMUnavailable as exc:
            out = _offline_answer(question, tools)
            out["note"] = f"AI unavailable ({exc}); answered in offline mode."
            return out
    return _offline_answer(question, tools)


__all__ = ["answer", "SYSTEM_PROMPT", "SUGGESTED_QUESTIONS", "display_name"]
