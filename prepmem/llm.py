"""LLM clients, a disk cache, a call tracker and JSON helpers.

All LLM traffic goes through ``CachedLLM`` + ``CallTracker`` so that
(1) re-runs and dropped Colab sessions never pay twice, and
(2) metrics count *logical* calls of the method, cached or not.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import requests

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLMParseError(LLMError):
    """The model replied, but its output is unusable (a per-question failure)."""


def is_infra_error(e: BaseException) -> bool:
    """True for infrastructure failures (server/connection errors after retries, embedder
    outages): these must abort the run instead of being logged as a wrong answer, so a
    resume re-runs the question. ``LLMParseError`` (bad model output) is NOT infra."""
    return isinstance(e, LLMError) and not isinstance(e, LLMParseError)


@dataclass
class LLMReply:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False


@dataclass
class CallRecord:
    role: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cached: bool


@dataclass
class CallTracker:
    """Records every logical LLM call. Use begin_question()/snapshot() per question."""

    records: list = field(default_factory=list)
    _start: int = 0

    def add(self, role: str, reply: LLMReply) -> None:
        self.records.append(CallRecord(role, reply.prompt_tokens, reply.completion_tokens,
                                       reply.latency_s, reply.cached))

    def begin_question(self) -> None:
        self._start = len(self.records)

    def snapshot(self) -> dict:
        recs = self.records[self._start:]
        by_role: dict[str, int] = {}
        for r in recs:
            by_role[r.role] = by_role.get(r.role, 0) + 1
        return {
            "llm_calls": len(recs),
            "llm_calls_by_role": by_role,
            "prompt_tokens": sum(r.prompt_tokens for r in recs),
            "completion_tokens": sum(r.completion_tokens for r in recs),
            "llm_latency_s": round(sum(r.latency_s for r in recs), 3),
            "cache_hits": sum(1 for r in recs if r.cached),
        }


class LLMClient:
    """Abstract client. ``complete`` returns an LLMReply; ``chat`` returns text."""

    model_id: str = "abstract"
    temperature: float = 0.0
    seed: int = 0

    def complete(self, messages: list[dict], role: str = "", **kw) -> LLMReply:
        raise NotImplementedError

    def chat(self, messages: list[dict], role: str = "", tracker: Optional[CallTracker] = None,
             **kw) -> str:
        reply = self.complete(messages, role=role, **kw)
        if tracker is not None:
            tracker.add(role, reply)
        return reply.text


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think(text: str) -> str:
    """Remove reasoning traces from a reply: complete ``<think>...</think>`` blocks, a dangling
    prefix ending in ``</think>`` (opening tag missing), and an unterminated leading ``<think>``
    (the reply was cut off while still reasoning -> nothing usable, returns "")."""
    text = text or ""
    if "think>" not in text.lower():
        return text
    out = _THINK_BLOCK.sub("", text)
    low = out.lower()
    i = low.find("</think>")
    if i >= 0:
        out = out[i + len("</think>"):]
    if out.lstrip().lower().startswith("<think>"):
        out = ""
    return out.strip()


def _think_unsupported(resp) -> bool:
    """HTTP 400 complaining about the "think" option = model lacks the thinking capability."""
    if getattr(resp, "status_code", None) != 400:
        return False
    try:
        body = str(resp.text or "")
    except Exception:  # pragma: no cover
        body = ""
    return "think" in body.lower()  # covers "think" and "thinking"


class OllamaClient(LLMClient):
    """Ollama /api/chat client.

    ``think``: top-level "think" flag for thinking-capable models (qwen3.5, gemma4);
    False (default) disables reasoning (fast, clean JSON); None omits the field.
    If the server rejects the field (HTTP 400 mentioning think/thinking: the model has no
    thinking capability), the call is retried once without it and the client remembers
    (``_think_supported = False``). ``num_predict``: max generated tokens (None: server default).
    Reasoning traces (``message.thinking`` and any ``<think>`` block in content) are dropped.
    """

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen2.5:7b",
                 temperature: float = 0.0, seed: int = 0, num_ctx: int = 8192,
                 timeout: int = 600, max_attempts: int = 3, think: Optional[bool] = False,
                 num_predict: Optional[int] = 2048):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.think = think
        self.num_predict = num_predict
        if think is None and num_predict is None:
            self.model_id = f"ollama:{model}"  # legacy id: keeps old caches valid
        else:
            self.model_id = f"ollama:{model}|think={think}|np={num_predict}"
        self.temperature = temperature
        self.seed = seed
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.max_attempts = max_attempts
        self._think_supported = True

    def _payload(self, messages) -> dict:
        options = {"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx}
        if self.num_predict is not None:
            options["num_predict"] = self.num_predict
        payload = {"model": self.model, "messages": messages, "stream": False}
        if self.think is not None and self._think_supported:
            payload["think"] = self.think
        payload["options"] = options
        return payload

    def complete(self, messages, role="", **kw):
        last_err = None
        fallback_used = False
        attempt = 0
        while attempt < self.max_attempts:
            payload = self._payload(messages)
            t0 = time.time()
            try:
                r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                if "think" in payload and not fallback_used and _think_unsupported(r):
                    log.warning("model %s does not support 'think'; retrying without it",
                                self.model)
                    self._think_supported = False
                    fallback_used = True
                    continue  # capability fallback: not an infra failure, no attempt used
                r.raise_for_status()
                data = r.json()
                return LLMReply(
                    text=strip_think(data.get("message", {}).get("content", "") or ""),
                    prompt_tokens=int(data.get("prompt_eval_count") or 0),
                    completion_tokens=int(data.get("eval_count") or 0),
                    latency_s=time.time() - t0,
                )
            except Exception as e:  # network hiccups on Colab are common
                last_err = e
                log.warning("Ollama call failed (attempt %d): %s", attempt + 1, e)
                attempt += 1
                time.sleep(2 * attempt)
        raise LLMError(f"Ollama call failed: {last_err}")


class OpenAICompatClient(LLMClient):
    """Any /v1/chat/completions endpoint (Gemini OpenAI-compat, Groq, vLLM)."""

    def __init__(self, base_url: str, model: str, api_key: str = "", temperature: float = 0.0,
                 seed: int = 0, timeout: int = 300, max_attempts: int = 5,
                 min_interval_s: float = 0.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.model_id = f"openai:{base_url}:{model}"
        self.api_key = api_key
        self.temperature = temperature
        self.seed = seed
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.min_interval_s = min_interval_s  # simple rate limiting for free tiers
        self._last = 0.0

    def complete(self, messages, role="", **kw):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "seed": self.seed}
        last_err = None
        for attempt in range(self.max_attempts):
            wait = self.min_interval_s - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            t0 = time.time()
            self._last = t0
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=payload,
                                  headers=headers, timeout=self.timeout)
                if r.status_code == 429:
                    raise LLMError("rate limited (429)")
                r.raise_for_status()
                data = r.json()
                usage = data.get("usage") or {}
                return LLMReply(
                    text=data["choices"][0]["message"]["content"] or "",
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    latency_s=time.time() - t0,
                )
            except Exception as e:
                last_err = e
                log.warning("API call failed (attempt %d): %s", attempt + 1, e)
                time.sleep(min(60, 5 * (2 ** attempt)))
        raise LLMError(f"API call failed: {last_err}")


class MockLLM(LLMClient):
    """Test double: responder(messages, role) -> text."""

    def __init__(self, responder: Callable[[list, str], str], model_id: str = "mock"):
        self.responder = responder
        self.model_id = model_id
        self.calls: list[tuple[str, list]] = []

    def complete(self, messages, role="", **kw):
        self.calls.append((role, messages))
        text = self.responder(messages, role)
        prompt_tokens = sum(len(m.get("content", "")) for m in messages) // 4
        return LLMReply(text=text, prompt_tokens=prompt_tokens,
                        completion_tokens=len(text) // 4, latency_s=0.0)


class CachedLLM(LLMClient):
    """sqlite-backed cache around any client. Key = model id + messages + temperature + seed."""

    def __init__(self, inner: LLMClient, cache_path: str):
        self.inner = inner
        self.model_id = inner.model_id
        self.temperature = getattr(inner, "temperature", 0.0)
        self.seed = getattr(inner, "seed", 0)
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(cache_path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, text TEXT, "
            "prompt_tokens INT, completion_tokens INT, latency REAL)")
        self.conn.commit()

    def key(self, messages: list[dict]) -> str:
        blob = json.dumps({"m": self.model_id, "msgs": messages, "t": self.temperature,
                           "s": self.seed}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def complete(self, messages, role="", **kw):
        k = self.key(messages)
        with self._lock:
            row = self.conn.execute(
                "SELECT text, prompt_tokens, completion_tokens, latency FROM cache WHERE key=?",
                (k,)).fetchone()
        if row is not None:
            return LLMReply(text=row[0], prompt_tokens=row[1], completion_tokens=row[2],
                            latency_s=row[3], cached=True)
        reply = self.inner.complete(messages, role=role, **kw)
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?)",
                              (k, reply.text, reply.prompt_tokens, reply.completion_tokens,
                               reply.latency_s))
            self.conn.commit()
        return reply


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str):
    """Return the first JSON object/array found in text, or raise LLMParseError.

    Objects and arrays containing an object are preferred over "trivial" arrays of
    scalars, so prose like "Step [1]: ... {json}" yields the object, not ``[1]``.
    """
    text = text or ""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    fallback = None
    for cand in candidates:
        for i, ch in enumerate(cand):
            if ch in "{[":
                try:
                    obj, _ = decoder.raw_decode(cand[i:])
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) or any(isinstance(x, dict) for x in obj):
                    return obj
                if fallback is None:
                    fallback = obj
    if fallback is not None:
        return fallback
    raise LLMParseError(f"no JSON found in: {text[:200]!r}")


def chat_json(client: LLMClient, messages: list[dict], role: str,
              tracker: Optional[CallTracker] = None):
    """Chat and parse JSON; one retry with a reminder (counted as another call)."""
    text = client.chat(messages, role=role, tracker=tracker)
    try:
        return extract_json(text)
    except LLMParseError:
        retry = messages + [{"role": "assistant", "content": text},
                            {"role": "user", "content": "Return ONLY valid JSON, nothing else."}]
        text2 = client.chat(retry, role=role, tracker=tracker)
        return extract_json(text2)
