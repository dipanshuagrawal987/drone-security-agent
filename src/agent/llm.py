"""Gemini client wrapper: caching, rate limiting, retries and a fallback flag.

Design goals (cost U2, reliability):
  * The API key is read from Streamlit secrets or the GEMINI_API_KEY
    environment variable. No key -> `available = False` and every agent
    quietly uses its offline fallback.
  * Every request is hashed (model + prompt + tools). The answer is saved
    under data/cache/ and reused, so asking the same thing twice costs
    nothing, and precomputed answers ship with the demo.
  * A simple token bucket keeps us under the free-tier rate limit; HTTP 429
    is retried with exponential backoff, then we give up and fall back.
  * Text, plus JPEG images only where a caller passes them explicitly (the
    run_folder.py descriptions send a few keyframes; the chatbot sends text only).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.config import CACHE_DIR, get_settings


class LLMUnavailable(Exception):
    """Raised when the model cannot be used (no key, rate-limited, error)."""


@dataclass
class LLMResult:
    text: str = ""
    function_calls: list[dict] = field(default_factory=list)   # [{"name":..., "args":{...}}]
    raw: dict | None = None          # the model's message, replayed in the next turn
    cached: bool = False
    model: str = ""


def _read_api_key() -> str | None:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key.strip()
    try:
        import streamlit as st
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:          # no Streamlit, or no secrets file: that's fine
        pass
    return None


class LLM:
    def __init__(self, settings: dict | None = None, cache_dir: Path | None = None,
                 api_key: str | None = None):
        self.s = settings or get_settings()
        g = self.s["gemini"]
        self.models = [g["model_id"], *g.get("fallback_model_ids", [])]
        self.temperature = float(g["temperature"])
        self.max_retries = int(g["max_retries"])
        self.per_minute = int(g["max_calls_per_minute"])
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self._key_given = api_key is not None      # "" means: deliberately no key (offline)
        self.api_key = api_key if api_key is not None else _read_api_key()
        self._client = None
        self._calls: list[float] = []
        self._lock = threading.Lock()
        self.calls_made = 0
        self.cache_hits = 0
        self.last_error: str | None = None
        # How long a call may wait for a free slot under the rate limit before giving up.
        # Short for the live chatbot (nobody should wait); scripts/run_auair.py raises it
        # for the batch precompute, which makes many calls in a row.
        self.max_wait_s = 10.0

    # -- status ---------------------------------------------------------------------
    @property
    def available(self) -> bool:
        # A key added later (e.g. in Streamlit Cloud's Secrets while the app is running)
        # is picked up without a restart: look again whenever there is none yet.
        if not self.api_key and not self._key_given:
            self.api_key = _read_api_key()
        return bool(self.api_key)

    def _client_or_raise(self):
        if not self.api_key:
            raise LLMUnavailable("no GEMINI_API_KEY configured")
        if self._client is None:
            from google import genai            # imported lazily (fast app start)
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    # -- cache ----------------------------------------------------------------------
    def _key(self, system: str, messages: list[dict], tools: list[dict] | None) -> str:
        # Images enter the key as their hash, not their bytes.
        msgs = [{**m, "images": [hashlib.sha256(b).hexdigest() for b in m["images"]]} if m.get("images") else m
                for m in messages]
        blob = json.dumps({"model": self.models[0], "system": system, "messages": msgs,
                           "tools": tools or []}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def _cache_get(self, key: str) -> LLMResult | None:
        p = self.cache_dir / f"{key}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            self.cache_hits += 1
            return LLMResult(text=d.get("text", ""), function_calls=d.get("function_calls", []),
                             raw=d.get("raw"), cached=True, model=d.get("model", ""))
        return None

    def _cache_put(self, key: str, res: LLMResult) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / f"{key}.json").write_text(json.dumps(
            {"text": res.text, "function_calls": res.function_calls, "raw": res.raw,
             "model": res.model}, default=str), encoding="utf-8")

    # -- rate limit -----------------------------------------------------------------
    def _wait_for_slot(self, max_wait_s: float | None = None) -> None:
        deadline = time.time() + (self.max_wait_s if max_wait_s is None else max_wait_s)
        while True:
            with self._lock:
                now = time.time()
                self._calls = [c for c in self._calls if now - c < 60]
                if len(self._calls) < self.per_minute:
                    self._calls.append(now)
                    return
                wait = 60 - (now - self._calls[0])
            if time.time() + wait > deadline:
                raise LLMUnavailable("local rate limit reached (free tier)")
            time.sleep(min(wait, 1.0))

    # -- conversion to the SDK's types ------------------------------------------------
    @staticmethod
    def _to_contents(messages: list[dict]):
        from google.genai import types
        contents, pending_tool_parts = [], []

        def flush():
            if pending_tool_parts:
                contents.append(types.Content(role="user", parts=list(pending_tool_parts)))
                pending_tool_parts.clear()

        for m in messages:
            if m["role"] == "tool":
                pending_tool_parts.append(types.Part.from_function_response(
                    name=m["name"], response={"result": m["response"]}))
                continue
            flush()
            if m["role"] == "user":
                parts = [types.Part.from_bytes(data=img, mime_type="image/jpeg") for img in m.get("images", [])]
                parts.append(types.Part.from_text(text=m["text"]))
                contents.append(types.Content(role="user", parts=parts))
            elif m["role"] == "model":
                if m.get("raw"):
                    contents.append(types.Content.model_validate(m["raw"]))
                else:
                    contents.append(types.Content(role="model",
                                                  parts=[types.Part.from_text(text=m.get("text", ""))]))
        flush()
        return contents

    @staticmethod
    def _to_tools(tools: list[dict] | None):
        if not tools:
            return None
        from google.genai import types
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["parameters"]) for t in tools]
        return [types.Tool(function_declarations=decls)]

    # -- main call ------------------------------------------------------------------
    def generate(self, system: str, messages: list[dict], tools: list[dict] | None = None,
                 json_output: bool = False) -> LLMResult:
        """One model turn. Raises LLMUnavailable if the model cannot be used."""
        key = self._key(system, messages, tools)
        hit = self._cache_get(key)
        if hit is not None:
            return hit
        client = self._client_or_raise()
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system, temperature=self.temperature, tools=self._to_tools(tools),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            response_mime_type="application/json" if (json_output and not tools) else None)
        contents = self._to_contents(messages)
        last_exc: Exception | None = None
        for model in self.models:
            for attempt in range(self.max_retries):
                self._wait_for_slot()
                try:
                    resp = client.models.generate_content(model=model, contents=contents, config=config)
                    self.calls_made += 1
                    calls = [{"name": fc.name, "args": dict(fc.args or {})}
                             for fc in (resp.function_calls or [])]
                    content = resp.candidates[0].content if resp.candidates else None
                    raw = content.model_dump(mode="json", exclude_none=True) if content else None
                    text = "" if calls else (resp.text or "")
                    res = LLMResult(text=text, function_calls=calls, raw=raw, model=model)
                    self._cache_put(key, res)
                    return res
                except errors.APIError as exc:          # HTTP error from the API
                    last_exc = exc
                    code = getattr(exc, "code", None)
                    if code == 429 and "per day" in str(exc).lower():
                        break                           # daily free-tier quota used up: next model
                    if code == 429 or (code and code >= 500):
                        time.sleep(2 ** attempt)        # 1 s, 2 s, 4 s
                        continue
                    if code in (400, 404) and "model" in str(exc).lower():
                        break                           # try the next model ID
                    self.last_error = str(exc)
                    raise LLMUnavailable(str(exc)) from exc
                except Exception as exc:                # network problems etc.
                    last_exc = exc
                    time.sleep(2 ** attempt)
        self.last_error = str(last_exc)
        raise LLMUnavailable(f"Gemini request failed: {last_exc}")


_LLM: LLM | None = None


def get_llm() -> LLM:
    """Shared client (one per process)."""
    global _LLM
    if _LLM is None:
        _LLM = LLM()
    return _LLM


def set_llm(llm: Any) -> None:
    """Replace the shared client (used by tests to plug in a fake model)."""
    global _LLM
    _LLM = llm
