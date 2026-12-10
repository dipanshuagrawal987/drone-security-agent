"""One-sentence AI summary of the whole night (brownie point B9).

Built from scenario_overview() + the most serious alerts, so the model only
sees facts we computed. The result is cached in the database (`meta`), so
the dashboard never pays for it on page load. Without an API key a fixed
template is used instead.
"""
from __future__ import annotations

import json
import re
from typing import Any

from src.agent.llm import LLMUnavailable, get_llm
from src.agent.tools import AgentTools
from src.cloud.formatting import hhmm

SEV_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}

SYSTEM_PROMPT = ("You write a one-sentence summary of a night of drone security patrol for the property "
                 "owner. Use only the facts given. Exactly ONE sentence, at most 45 words, plain English, "
                 "include the most important alert with its time.")


def _top_alerts(db, n: int = 3):
    # Most severe first; on ties prefer the cloud's own alert over the raw edge alarm.
    return sorted(db.alerts(), key=lambda a: (SEV_RANK.get(a.severity, 9), a.t, a.source == "edge"))[:n]


def fallback_summary(db) -> str:
    ov = AgentTools(db).scenario_overview()
    n_obj = ov["total_count"]
    n_ev = sum(ov["events_by_type"].values())
    alerts = db.alerts()
    start = ov["start"][11:16] if ov["start"] else "?"
    end = ov["end"][11:16] if ov["end"] else "?"
    top = _top_alerts(db, 1)
    tail = f", including: {top[0].message.rstrip('.')}" if top else ""
    return (f"Between {start} and {end} the drone logged {n_obj} objects and {n_ev} events, "
            f"raising {len(alerts)} alerts{tail}.")


def _one_sentence(text: str) -> str:
    text = " ".join((text or "").split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    return (m.group(1) if m else text).strip()


def one_sentence_summary(db, llm: Any = None, force_offline: bool = False, refresh: bool = False) -> dict:
    """{"text": ..., "mode": "AI agent" | "offline mode"}; cached in meta."""
    cached = db.get_meta("summary")
    if cached and not refresh:
        return cached
    llm = llm or get_llm()
    result = {"text": fallback_summary(db), "mode": "offline mode"}
    if not force_offline and getattr(llm, "available", False):
        facts = {"overview": AgentTools(db).scenario_overview(),
                 "top_alerts": [{"time": hhmm(a.t), "severity": a.severity, "message": a.message}
                                for a in _top_alerts(db)]}
        try:
            res = llm.generate(SYSTEM_PROMPT, [{"role": "user", "text": json.dumps(facts, default=str)}])
            if res.text.strip():
                result = {"text": _one_sentence(res.text), "mode": "AI agent"}
        except LLMUnavailable:
            pass
    db.set_meta("summary", result)
    db.commit()
    return result
