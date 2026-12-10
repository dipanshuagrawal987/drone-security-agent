"""Alert investigator agent: turns a serious alert into a recommendation.

Runs ONLY for high and critical alerts (settings investigator.severities, to keep
AI cost low), once per run, when scripts/run_auair.py precomputes it, never on
page load. The result is stored in the alert's `recommendation` column.

AI mode: the model gets the alert, decides what context matters (has this object
been here before? how close did it come, and for how long? was there footage
just before? what else happened around then?), looks it up with the same
read-only tools, and returns:
    {"assessment": "...", "risk": "low|medium|high",
     "recommended_action": "...", "evidence": ["...", "..."]}
The recommended action must be built from a fixed menu (ALLOWED_ACTIONS).

Offline mode: a deterministic template using the object's events and the
footage gaps. Both modes are labelled.
"""
from __future__ import annotations

import json
import re
from datetime import timedelta
from typing import Any

from src.agent.llm import LLMUnavailable, get_llm
from src.agent.tools import TOOL_SPECS, AgentTools, run_tool
from src.cloud.derived import get_derived
from src.cloud.formatting import display_name, duration_text, hhmm, hhmmss
from src.models import Alert

ALLOWED_ACTIONS = ["re-check the area around the flight start point with the drone",
                   "extend hover over the object", "notify owner", "notify security guard",
                   "review footage for a time window", "no action needed"]

ACTIONS_TEXT = "; ".join(ALLOWED_ACTIONS)

SYSTEM_PROMPT = f"""You are a security analyst investigating ONE alert raised by a drone patrol system.
The data is real drone footage of public roads: there are no zones or property boundaries, and positions are
relative to the flight start point (a stand-in for the drone's dock). Passers-by on a public road are normal.
Use the tools to gather the context that matters (the object's earlier visits and stops, how close it came,
gaps in the footage before the alert, other alerts around the same time). Use at most a few tool calls.
Then reply with ONLY a JSON object, no other text:
{{"assessment": "one or two sentences", "risk": "low|medium|high",
  "recommended_action": "a concrete instruction", "evidence": ["short bullet with a time", "..."]}}
The recommended_action must combine only these actions: {ACTIONS_TEXT}.
Base everything on tool results. Mention times as HH:MM:SS. Say when something was inferred or not observed."""


def _parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", (text or "").strip(), re.S)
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
    """Deterministic recommendation from the object's history and the footage gaps."""
    d = get_derived(db)
    s = db.settings
    t = a.t
    window = f"{hhmmss(t - timedelta(minutes=2))}-{hhmmss(t + timedelta(minutes=2))}"
    evidence = [f"{hhmmss(t)} {a.message}"]

    # Footage just before the alert.
    gaps = [(g0, g1) for g0, g1 in d.coverage.gaps(t - timedelta(minutes=5), t, min_s=5)]
    if gaps:
        g0, g1 = max(gaps, key=lambda g: g[1] - g[0])
        evidence.append(f"No footage {hhmmss(g0)}-{hhmmss(g1)} ({duration_text((g1 - g0).total_seconds())}) "
                        f"in the 5 minutes before")

    # Other serious alerts close in time.
    near = [x for x in db.alerts(start=t - timedelta(minutes=2), end=t + timedelta(minutes=2))
            if x.id != a.id and x.severity in ("high", "critical")]
    if near:
        evidence.append(f"{len(near)} other high/critical alert(s) within 2 min: "
                        + "; ".join(f"{hhmmss(x.t)} {x.rule_id}" for x in near[:3]))

    visits, stops, closest = [], [], None
    name = "The person"
    if a.object_id:
        name = display_name(a.object_id, s)
        evs = [e for e in d.events if e.object_id == a.object_id]
        visits = [e for e in evs if e.type == "APPEARED"]
        stops = sorted((e for e in evs if e.type in ("STOPPED", "LOITER")), key=lambda e: -(e.duration_s or 0))
        res = d.motion.get(a.object_id)
        if res and res.points:
            p = min(res.points, key=lambda p: p.distance_m)
            closest = (p.distance_m, p.t)
        if len(visits) > 1:
            evidence.append(f"{name} seen {len(visits)} times: " + ", ".join(hhmm(e.time) for e in visits[:6]))
        if stops:
            st = stops[0]
            evidence.append(f"Longest stop {duration_text(st.duration_s)} from {hhmmss(st.time)}"
                            + (" (partly not observed directly)" if st.inferred else ""))
        if closest:
            evidence.append(f"Closest to the start point: {closest[0]:.0f} m at {hhmmss(closest[1])}")
        left = [e for e in evs if e.type == "LEFT_VIEW" and e.time >= t]
        evidence.append(f"Left the camera view at {hhmmss(left[0].time)}" if left else
                        "Still in view when the footage ended")

    is_person = (a.object_id or "").startswith("person") or a.rule_id == "EDGE_BACKUP"
    if a.rule_id == "EDGE_BACKUP":
        risk = "high"
        assessment = ("The drone's own backup rule saw a person within the protected radius of the flight start "
                      f"point at {hhmmss(t)}; on a real dock this would sound a local alarm.")
        action = ("Notify security guard; re-check the area around the flight start point with the drone; "
                  f"review footage for {window}.")
    elif a.rule_id == "PERSON_LOITER":
        long_stay = bool(stops) and (stops[0].duration_s or 0) >= 120
        risk = "high" if a.severity == "high" or long_stay else "medium"
        assessment = (f"{name} stood still near the flight start point for "
                      f"{duration_text(stops[0].duration_s) if stops else 'over a minute'}; on a public road this "
                      "is often someone waiting, but it is worth a look.")
        action = f"Extend hover over the object until they leave; notify owner; review footage for {window}."
    elif a.rule_id == "CLOSE_APPROACH" and is_person:
        risk = "medium" if len(visits) <= 1 else "high"
        assessment = (f"{name} came within {closest[0]:.0f} m of the flight start point"
                      if closest else f"{name} came close to the flight start point")
        assessment += (f" and was seen {len(visits)} times." if len(visits) > 1 else
                       ", seen once; likely a passer-by.")
        action = ("Re-check the area around the flight start point with the drone; notify owner if the person "
                  f"stays; review footage for {window}.")
    else:
        risk = "medium"
        assessment = f"{a.message} ({a.reason})."
        action = f"Review footage for {window}; notify owner if unexpected."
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


def run_investigations(db, llm: Any = None, force_offline: bool = False, redo: bool = False,
                       force: bool = False) -> int:
    """Investigate every high/critical alert that has no recommendation yet. Returns how many.

    redo=True also redoes the ones written in offline mode (e.g. after adding a Gemini key),
    but keeps those the AI already wrote; force=True redoes all of them."""
    levels = db.settings["investigator"]["severities"]
    n = 0
    for a in db.alerts(severity=levels):
        if a.recommendation and not force:
            try:
                ai_done = json.loads(a.recommendation).get("mode") == "AI agent"
            except (ValueError, AttributeError):
                ai_done = False
            if not redo or ai_done:
                continue
        result = investigate(db, a, llm=llm, force_offline=force_offline)
        db.set_recommendation(a.id, json.dumps(result))
        n += 1
    return n


__all__ = ["investigate", "run_investigations", "ALLOWED_ACTIONS"]
