"""Alert investigator agent: turns a serious alert into a recommendation.

Runs ONLY for high and critical alerts (cost control, U2), once, during
precompute (scripts/run_pipeline.py) - never on page load.

AI mode: the model gets the alert, decides what context matters (was the
gate watched before? has this object been here before? what else happened
around that time?), looks it up with the same read-only tools, and returns:
    {"assessment": "...", "risk": "low|medium|high",
     "recommended_action": "...", "evidence": ["...", "..."]}
The recommended action must be built from a fixed menu (re-check zone with
drone, extend hover, notify owner, notify guard, review footage, no action).

Offline mode: a deterministic template using coverage gaps and visit counts.
"""
from __future__ import annotations

import json
import re
from datetime import timedelta
from typing import Any

from src.agent.llm import LLMUnavailable, get_llm
from src.agent.tools import TOOL_SPECS, AgentTools, run_tool
from src.cloud.events import build_engine, derive_events
from src.cloud.formatting import display_name, hhmm
from src.cloud.zones import zone_label
from src.models import Alert

ALLOWED_ACTIONS = ["re-check zone with drone", "extend hover at zone", "notify owner",
                   "notify security guard", "review footage for a time window", "no action needed"]

SYSTEM_PROMPT = f"""You are a security analyst investigating ONE alert raised by a drone patrol system.
Use the tools to gather the context that matters (coverage of the area before the alert, earlier visits
by the same object, other events or alerts around the same time). Use at most a few tool calls.
Then reply with ONLY a JSON object, no other text:
{{"assessment": "one or two sentences", "risk": "low|medium|high",
  "recommended_action": "a concrete instruction", "evidence": ["short bullet with a time", "..."]}}
The recommended_action must combine only these actions: {", ".join(ALLOWED_ACTIONS)}.
Base everything on tool results. Mention times as HH:MM. Say when something was inferred or unwatched."""


def _parse_json(text: str) -> dict | None:
    text = (text or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    if not all(k in d for k in ("assessment", "risk", "recommended_action", "evidence")):
        return None
    d["risk"] = str(d["risk"]).lower() if str(d["risk"]).lower() in ("low", "medium", "high") else "medium"
    if not isinstance(d["evidence"], list):
        d["evidence"] = [str(d["evidence"])]
    return d


def _alert_json(a: Alert) -> dict:
    return {"id": a.id, "time": a.t.isoformat(), "rule_id": a.rule_id, "severity": a.severity,
            "object_id": a.object_id, "message": a.message, "reason": a.reason, "source": a.source}


def _ai_investigate(a: Alert, tools: AgentTools, llm) -> dict:
    max_calls = int(tools.s["agent"]["max_tool_calls"])
    msgs: list[dict] = [{"role": "user", "text": "Investigate this alert:\n" + json.dumps(_alert_json(a))}]
    trace, calls = [], 0
    while True:
        allow = calls < max_calls
        res = llm.generate(SYSTEM_PROMPT if allow else SYSTEM_PROMPT + "\nAnswer now with the JSON.",
                           msgs, TOOL_SPECS if allow else None)
        if res.function_calls and allow:
            msgs.append({"role": "model", "raw": res.raw, "calls": res.function_calls})
            for fc in res.function_calls:
                calls += 1
                result = run_tool(tools, fc["name"], fc.get("args"))
                trace.append({"tool": fc["name"], "args": fc.get("args", {})})
                msgs.append({"role": "tool", "name": fc["name"], "response": result})
            continue
        parsed = _parse_json(res.text)
        if parsed is None:
            raise LLMUnavailable("model did not return valid JSON")
        parsed["mode"] = "AI agent"
        parsed["tool_trace"] = trace
        return parsed


def _fallback(a: Alert, db) -> dict:
    """Deterministic recommendation from coverage gaps and visit history."""
    cov = build_engine(db).coverage
    t = a.t
    evidence = [f"{hhmm(t)} {a.message}"]
    name = display_name(a.object_id, db.settings) if a.object_id else "Object"
    zone = {"RESTRICTED_NIGHT": "restricted", "EDGE_BACKUP": "restricted"}.get(a.rule_id, "main_gate")

    # Coverage of the relevant zone in the hour before the alert.
    before = t - timedelta(hours=1)
    gaps = [(g0, g1) for g0, g1 in cov.coverage_gaps(zone, before, t)
            if (g1 - g0).total_seconds() >= 120]
    longest = max(gaps, key=lambda g: g[1] - g[0], default=None)
    if longest:
        mins = round((longest[1] - longest[0]).total_seconds() / 60)
        evidence.append(f"{zone_label(zone).capitalize()} unwatched {hhmm(longest[0])}-{hhmm(longest[1])} ({mins} min)")
    pct = cov.coverage_percent(zone, before, t)
    evidence.append(f"{zone_label(zone).capitalize()} watched {pct:.0f}% of the hour before")

    visits = []
    if a.object_id:
        evs = derive_events(db, object_id=a.object_id)
        visits = [e for e in evs if e.type == "IN"]
        if len(visits) > 1:
            evidence.append(f"{name} entered {len(visits)} times: " + ", ".join(hhmm(e.time) for e in visits))
        stays = [e for e in evs if e.type in ("LOITER", "PARKED")]
        for s in stays[:1]:
            evidence.append(f"Stationary at {zone_label(s.zone)} from {hhmm(s.time)} "
                            f"for {round((s.duration_s or 0) / 60)} min")
        outs = [e for e in evs if e.type == "OUT" and e.time >= t]
        if outs:
            evidence.append(f"Left at {hhmm(outs[0].time)}")
        elif a.object_id.startswith("person"):
            evidence.append("No exit recorded after the alert")

    window = f"{hhmm(t - timedelta(minutes=10))}-{hhmm(t + timedelta(minutes=10))}"
    if a.rule_id in ("RESTRICTED_NIGHT", "EDGE_BACKUP"):
        risk = "high"
        assessment = (f"Someone was detected inside the restricted storage area at night ({hhmm(t)}); "
                      f"nobody is expected there after 23:00.")
        action = (f"Notify security guard now; re-check zone with drone over the restricted area; "
                  f"review footage for {window}.")
    elif a.rule_id == "PERSON_LOITER":
        risk = "high" if a.severity == "high" else "medium"
        assessment = f"A person stood at the {zone_label('main_gate')} for several minutes around midnight."
        action = (f"Notify owner; extend hover at zone main gate until the person leaves; "
                  f"review footage for {window}.")
    elif a.rule_id == "NIGHT_ENTRY" and "between" in a.message:
        risk = "high"
        gap_txt = (f"the main gate was unwatched for {round((longest[1] - longest[0]).total_seconds() / 60)} min "
                   f"before this" if longest else "the entry was not observed")
        assessment = f"{name} came onto the property while the drone was away; {gap_txt}."
        action = (f"Re-check zone with drone where it is now; notify owner; review footage for "
                  f"{hhmm(longest[0]) if longest else hhmm(t - timedelta(minutes=30))}-{hhmm(t)}.")
    elif a.rule_id == "NIGHT_ENTRY":
        risk = "medium" if visits and len(visits) > 1 else "high"
        assessment = f"{name} entered the property at night ({hhmm(t)}), observed directly by the drone."
        action = "Notify owner; extend hover at zone main gate; re-check zone with drone in 10 min."
    else:
        risk = "medium"
        assessment = f"{a.message} ({a.reason})."
        action = "Review footage for " + window + "; notify owner if unexpected."
    return {"assessment": assessment, "risk": risk, "recommended_action": action,
            "evidence": evidence, "mode": "offline mode", "tool_trace": []}


def investigate(db, alert: Alert, llm: Any = None, force_offline: bool = False) -> dict:
    llm = llm or get_llm()
    if not force_offline and getattr(llm, "available", False):
        try:
            return _ai_investigate(alert, AgentTools(db), llm)
        except LLMUnavailable:
            pass
    return _fallback(alert, db)


def run_investigations(db, llm: Any = None, force_offline: bool = False, redo: bool = False) -> int:
    """Investigate every high/critical alert that has no recommendation yet."""
    levels = db.settings["investigator"]["severities"]
    n = 0
    for a in db.alerts(severity=levels):
        if a.recommendation and not redo:
            continue
        result = investigate(db, a, llm=llm, force_offline=force_offline)
        db.set_recommendation(a.id, json.dumps(result))
        n += 1
    return n
