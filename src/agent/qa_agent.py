"""Q&A agent (the Chatbot page): answers questions about one flight using the tools.

AI mode (Gemini, function calling):
  1. The model reads the question and decides which tools to call.
  2. Our code runs those tools and hands back the JSON results.
  3. Repeat until the model writes an answer (max `agent.max_tool_calls`).
Every call is recorded in `tool_trace`, which the dashboard shows under
"How the agent got this", so it is clear WHERE each fact came from.

Offline mode (no API key, or rate-limited): a small keyword router recognises
the suggested questions (and close variants), calls the SAME tools directly and
fills in answer templates. The UI labels which mode answered.
"""
from __future__ import annotations

import re
from datetime import timedelta
from typing import Any

from src.agent.llm import LLMUnavailable, get_llm
from src.agent.tools import TOOL_SPECS, AgentTools, run_tool, summarise_result
from src.cloud.formatting import display_name, duration_text, split_object_id
from src.models import OBJECT_TYPES

SYSTEM_PROMPT_TEMPLATE = """You are a security analyst reviewing one drone flight.
The data is REAL drone footage of public roads (the AU-AIR dataset), session {session}, recorded {date} between
{start} and {end}. There are NO zones, gates or property boundaries: every position, distance and direction is
relative to the FLIGHT START POINT (where the drone took off; it stands in for the drone's dock).
The objects were found by: {stage}. {stage_note}
Object IDs are type-colour-number (e.g. car-white-2); a look-alike vehicle on a later visit can get the same ID.
The "after-hours" alerts use a demo window ({after_hours}), not real opening hours.

Rules:
- Answer ONLY from tool results. Call tools to look things up; never guess or invent objects, times or events.
- Give times as HH:MM or HH:MM:SS (real recording times).
- If an event is inferred, say it was not observed directly and give its time window.
- If there was no footage at the time asked about, say so plainly (use get_coverage).
- Use the names from the tools (e.g. "White car #2") and mention the object ID in brackets when useful.
- Keep answers short: a few sentences or a short bullet list."""

STAGE_NOTES = {
    "A": "These are the dataset's hand-labelled boxes, used as a perfect detector.",
    "B": "These are YOLO26-nano detections on the raw frames; it misses many objects seen from above "
         "(use compare_stages for its accuracy).",
}

COLOURS = ("white", "black", "grey", "gray", "red", "blue", "green", "yellow", "dark", "light")
_TIME = r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b"


def system_prompt(tools: AgentTools) -> str:
    db = tools.db
    stage = db.get_meta("stage") or "A"
    from src.config import after_hours_text
    return SYSTEM_PROMPT_TEMPLATE.format(
        session=db.get_meta("session") or "?", date=tools.data_start.date().isoformat() if tools.data_start else "?",
        start=tools.data_start.strftime("%H:%M:%S") if tools.data_start else "?",
        end=tools.data_end.strftime("%H:%M:%S") if tools.data_end else "?",
        stage=db.get_meta("stage_label") or stage, stage_note=STAGE_NOTES.get(stage, ""),
        after_hours=after_hours_text(tools.s))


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
    system = system_prompt(tools)
    trace = Trace(tools)
    messages: list[dict] = []
    for h in (history or [])[-6:]:                     # a little chat memory
        messages.append({"role": "user" if h["role"] == "user" else "model", "text": h["content"]})
    messages.append({"role": "user", "text": question})
    calls = 0
    while True:
        allow_tools = calls < max_calls
        res = llm.generate(system if allow_tools else system + "\nYou have used all your tool calls: answer now.",
                           messages, TOOL_SPECS if allow_tools else None)
        if res.function_calls and allow_tools:
            messages.append({"role": "model", "raw": res.raw, "text": "", "calls": res.function_calls})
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
        if word in ("people", "persons", "pedestrian", "pedestrians", "someone"):
            return "person"
        if word in ("vehicle", "vehicles"):
            return "vehicle"
        if word in ("lorry", "lorries", "pickup"):
            return "truck"
        if word in ("bicycle", "bicycles", "motorbike", "motorbikes", "motorcycle", "cyclist"):
            return "bike"
    return None


def _find_colour(q: str) -> str | None:
    for word in re.findall(r"[a-z]+", q):
        if word in COLOURS:
            return "grey" if word == "gray" else word
    return None


def _hm(iso: str | None) -> str:
    return iso[11:16] if iso else "?"


def _hms(iso: str | None) -> str:
    return iso[11:19] if iso else "?"


def _offline_answer(question: str, tools: AgentTools) -> dict:
    q = question.lower().strip()
    tr = Trace(tools)
    times = re.findall(_TIME, q)
    otype, colour = _find_type(q), _find_colour(q)
    filt = {k: v for k, v in (("object_type", otype), ("colour", colour)) if v}
    after = re.search(r"\b(after|since|from)\s+" + _TIME, q)
    before = re.search(r"\b(before|until|till)\s+" + _TIME, q)
    window = {}
    if after:
        window["start"] = after.group(2)
    if before:
        window["end"] = before.group(2)

    def done(text: str) -> dict:
        return {"answer": text, "tool_trace": tr.steps, "mode": "offline mode"}

    def what(default: str = "object") -> str:
        t = {"person": "person", "vehicle": "vehicle"}.get(otype or "", otype or default)
        return " ".join(x for x in (colour, t) if x)

    # 0. Gemini's descriptions (uploaded runs): "What did Gemini say about the objects?"
    if re.search(r"\b(gemini|describe|description|descriptions|look like|looks like)\b", q):
        r = tr.call("get_object_descriptions", filt)
        if not r.get("objects"):
            return done(r.get("note") or f"Gemini described no {what()} in this run.")
        lines = []
        for o in r["objects"][:15]:
            texts = "; ".join(f"{d['time']} {d['text']}" for d in o["descriptions"][:3])
            lines.append(f"- {o['name']} ({o['object_id']}): {texts}")
        pend = f"\n({r['pending']} description(s) still pending: Gemini's daily quota ran out)" if r["pending"] else ""
        return done(f"Gemini described {r['total_count']} object(s) from the frames:\n" + "\n".join(lines) + pend)

    # 1. Stage comparison: "How accurate was YOLO compared with the annotations?"
    if re.search(r"\b(yolo|accura|precision|recall|annotat|stage a|stage b|compare|comparison|detector)", q):
        r = tr.call("compare_stages")
        if "summary" not in r:
            return done(r.get("note", "No comparison is available for this session."))
        s = r["summary"]
        return done(f"{s['detector']}\n\n{s['downstream']}")

    # 2. "Which person stood still the longest?"
    if re.search(r"(stood|stand|standing|stopped|stayed|still|parked|wait|loiter).*(longest|most|long)|longest", q):
        args = {"event_type": "STOPPED", "order_by": "duration", **filt, **window}
        r = tr.call("get_events", args)
        if not r["events"]:
            return done(f"No {what()} was recorded standing still.")
        best = r["events"][0]
        others = "".join(f"\n- {e['text']}" for e in r["events"][1:4])
        return done(f"{best['name']} ({best['object_id']}) stood still the longest: "
                    f"{duration_text(best['duration_s'])} from {_hms(best['time'])}"
                    f"{' (partly not observed directly)' if best['inferred'] else ''}, "
                    f"{best['distance_m']:.0f} m from the start point."
                    + (f"\nNext longest:{others}" if others else ""))

    # 3. "Which vehicles came towards the start point after 09:15?"
    if re.search(r"(towards|toward|approach|closer|coming to)", q) or re.search(r"(moving|drove|went) away", q):
        etype = "MOVING_AWAY" if re.search(r"away", q) else "APPROACHING"
        args = {"event_type": etype, **filt, **window}
        r = tr.call("get_events", args)
        span = (f" after {window['start']}" if "start" in window else "") + \
               (f" before {window['end']}" if "end" in window else "")
        verb = "moved away from" if etype == "MOVING_AWAY" else "came towards"
        if not r["events"]:
            return done(f"No {what('object')} {verb} the start point{span}.")
        names = Counter_names(r["events"])
        lines = "\n".join(f"- {e['text']}" for e in r["events"][:15])
        more = f"\n(showing 15 of {r['total_count']})" if r["total_count"] > 15 else ""
        shown = ", ".join(names[:10]) + (f" and {len(names) - 10} more" if len(names) > 10 else "")
        return done(f"{len(names)} {what('object')}{'s' if len(names) != 1 else ''} {verb} the flight start point"
                    f"{span} ({r['total_count']} time{'s' if r['total_count'] != 1 else ''}): "
                    f"{shown}.\n{lines}{more}")

    # 4. "How many times was the white car seen?"
    if re.search(r"how many times|how often|number of times", q):
        r = tr.call("count_events", {"event_type": "APPEARED", **filt, **window})
        if r["count"] == 0:
            return done(f"No {what()} was recorded.")
        per = "; ".join(f"{b['name']} ({b['object_id']}): {b['count']}" for b in r["by_object"][:8])
        n = r["count"]
        note = (" Each appearance is one visit (a new visit starts after it was out of view). Look-alike "
                "vehicles can share an ID, so this counts visits of that ID, not necessarily one car."
                if otype in VEHICLE_IDS else "")
        return done(f"The {what()} was seen {n} time{'s' if n != 1 else ''}: {per}.{note}")

    # 5. "Show all truck events"
    if re.search(r"\bevents?\b", q) and (re.search(r"show|list|all|every", q) or otype or colour):
        r = tr.call("get_events", {**filt, **window})
        if not r["events"]:
            return done(f"No events were recorded for {what('that')}.")
        lines = "\n".join(f"- {e['text']}" for e in r["events"])
        extra = f"\n(showing {r['returned']} of {r['total_count']})" if r["truncated"] else ""
        return done(f"{r['total_count']} event(s) for {what('all objects')}:\n{lines}{extra}")

    # 6. "Any alerts? Why?"
    if re.search(r"\b(alert|alerts|alarm|alarms|warning)", q):
        sev = next((s for s in ("critical", "high", "medium", "low", "info") if s in q), None)
        r = tr.call("get_alerts", {"severity": sev, **window} if sev else window)
        if not r["alerts"]:
            return done(f"No {sev + ' ' if sev else ''}alerts were raised.")
        rank = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
        top = sorted(r["alerts"], key=lambda a: (rank[a["severity"]], a["time"]))[:8]
        counts = ", ".join(f"{k} {v}" for k, v in sorted(r["by_rule"].items(), key=lambda kv: -kv[1]))
        lines = "\n".join(f"- [{a['severity'].upper()}] {_hms(a['time'])} {a['message']} Why: {a['reason']}"
                          for a in top)
        more = f"\n(the {r['total_count'] - len(top)} others are listed on the Data log page)" \
            if r["total_count"] > len(top) else ""
        return done(f"{r['total_count']} {sev + ' ' if sev else ''}alert(s) ({counts}). Most serious first:\n"
                    f"{lines}{more}")

    # 7. "What happened between 09:12 and 09:15?" / "What happened at 09:14?"
    if times:
        if len(times) >= 2:
            start, end = times[0], times[1]
            ev = tr.call("get_events", {"start": start, "end": end, **filt})
            al = tr.call("get_alerts", {"start": start, "end": end})
            cov = tr.call("get_coverage", {"start": start, "end": end})
            if "error" in ev:
                return done(f"Sorry: {ev['error']}")
            parts = [f"Between {start} and {end}:"]
            parts += [f"- {e['text']}" for e in ev["events"][:30]] or ["- No movement events recorded."]
            if ev["total_count"] > 30:
                parts.append(f"- ... and {ev['total_count'] - 30} more events")
            parts += [f"- ALERT [{a['severity']}] {a['message']}" for a in al["alerts"][:10]]
            if cov.get("gaps"):
                parts.append("No footage: " + "; ".join(f"{_hms(g['start'])}-{_hms(g['end'])} ({g['seconds']:.0f} s)"
                                                        for g in cov["gaps"][:5]) + ".")
            return done("\n".join(parts))
        t = times[0]
        base = tools.parse_time(t)
        fr = tr.call("describe_frame", {"time": t})
        win = {"start": (base - timedelta(minutes=1)).isoformat(), "end": (base + timedelta(minutes=1)).isoformat()}
        ev = tr.call("get_events", win)
        parts = [f"Nearest frame: {fr['description']}"]
        parts += [f"- {e['text']}" for e in ev["events"][:20]] or ["- No movement events within a minute."]
        return done("\n".join(parts))

    # 8. "Was there footage / any gaps?"
    if re.search(r"\b(gap|gaps|footage|watched|covered|coverage|blind|missing)\b", q):
        r = tr.call("get_coverage", window)
        if not r.get("gaps"):
            return done(f"There was footage the whole time from {_hms(r.get('start'))} to {_hms(r.get('end'))}.")
        lines = "\n".join(f"- {_hms(g['start'])}-{_hms(g['end'])} ({g['seconds']:.0f} s)" for g in r["gaps"])
        return done(f"{r['total_count']} gap(s) with no footage, {r['seconds_without_footage']} s in total:\n{lines}")

    # 9. "What objects were seen in this flight?"
    if re.search(r"object|vehicle|car|truck|person|people|who|what (did|was|were)|seen|overview|summary|flight", q):
        r = tr.call("list_objects", {**filt, **window})
        if not r["objects"]:
            return done(f"No {what()} was recorded.")
        by_type = {}
        for o in r["objects"]:
            by_type[o["type"]] = by_type.get(o["type"], 0) + 1
        head = ", ".join(f"{n} {t if n == 1 else PLURAL.get(t, t + 's')}" for t, n in by_type.items())
        lines = "\n".join(
            f"- {o['name']} ({o['object_id']}): seen {o['times_seen']}x between {_hm(o['first_seen'])} and "
            f"{_hm(o['last_seen'])}, {o['closest_m']:.0f}-{o['farthest_m']:.0f} m from the start point"
            + (f", stopped {duration_text(o['seconds_stopped'])} in total" if o["seconds_stopped"] else "")
            for o in sorted(r["objects"], key=lambda o: -o["sightings"])[:25])
        more = f"\n(25 most-seen shown of {r['total_count']})" if r["total_count"] > 25 else ""
        return done(f"{r['total_count']} object IDs ({head}):\n{lines}{more}")

    return done("In offline mode I can answer questions like:\n" + "\n".join(f"- {s}" for s in
                                                                             suggested_questions(tools.db)))


VEHICLE_IDS = {"car", "van", "truck", "bus", "bike", "vehicle"}
PLURAL = {"person": "people", "bus": "buses"}


def Counter_names(events: list[dict]) -> list[str]:
    """Distinct object names in first-seen order."""
    seen, out = set(), []
    for e in events:
        if e["object_id"] not in seen:
            seen.add(e["object_id"])
            out.append(f"{e['name']} ({e['object_id']})")
    return out


# ---------------------------------------------------------------------------
# Suggested questions (BUILD_SPEC_V2 Section 6), with times from this flight
# ---------------------------------------------------------------------------

def suggested_questions(db) -> list[str]:
    """The spec's suggested questions, with clock times and the example car adapted to the
    selected flight (the secondary session is at 14:22-14:33, not 09:xx)."""
    ds, de = db.get_meta("data_start"), db.get_meta("data_end")
    if ds and de:
        from datetime import datetime
        t0, t1 = datetime.fromisoformat(ds), datetime.fromisoformat(de)
        fmt = "%H:%M" if (t1 - t0) >= timedelta(minutes=5) else "%H:%M:%S"   # short runs need seconds
        a = (t0 + (t1 - t0) * 0.1).strftime(fmt)
        b = (t0 + (t1 - t0) * 0.4).strftime(fmt)
        mid = (t0 + (t1 - t0) * 0.5).strftime(fmt)
    else:
        a, b, mid = "09:12", "09:15", "09:15"
    ids = db.object_ids()
    car = "white car"
    if not any(i.startswith("car-white-") for i in ids):
        known = [i for i in ids if not i.startswith("person-") and split_object_id(i)[1] != "unknown"]
        if known:
            typ, col, _ = split_object_id(known[0])
            car = f"{col} {typ}"
    return [
        "What objects were seen in this flight?",
        "Show all truck events",
        f"How many times was the {car} seen?",
        f"What happened between {a} and {b}?",
        "Any alerts? Why?",
        "Which person stood still the longest?",
        f"Which vehicles came towards the start point after {mid}?",
        ("What did Gemini say about the objects?" if db.get_meta("source") == "upload"
         else "How accurate was YOLO compared with the annotations?"),
    ]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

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


__all__ = ["answer", "system_prompt", "suggested_questions", "display_name"]
