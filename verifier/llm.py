"""Local inference client (Ollama HTTP API). Localhost only: anything else is refused in code.

Responses can contain reference solutions, so nothing here logs or prints them. Set
WV_DEBUG_REFERENCE=1 to dump raw responses to stderr while developing.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from urllib.parse import urlparse

DEFAULT_HOST = os.environ.get("WV_OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("WV_MODEL", "qwen3-vl:8b-instruct")
_LOCAL = {"127.0.0.1", "localhost", "::1", "[::1]"}


class LLMError(RuntimeError):
    pass


def _debug(label: str, text: str) -> None:
    if os.environ.get("WV_DEBUG_REFERENCE") == "1":
        print(f"[debug {label}] {text}", file=sys.stderr)


class OllamaClient:
    def __init__(self, host: str = DEFAULT_HOST, timeout: float = 180.0):
        u = urlparse(host)
        if u.hostname not in _LOCAL:
            raise ValueError(f"refusing non-local inference host {host!r} (hard rule: local only)")
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(self.host + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMError(f"local model server not reachable: {e}") from None

    def available(self) -> bool:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def models(self) -> list[str]:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=5) as r:
                return [m["name"] for m in json.loads(r.read().decode()).get("models", [])]
        except Exception:
            return []

    def chat(self, model: str, messages: list[dict], *, schema: dict | None = None, temperature: float = 0.0,
             seed: int | None = None, num_predict: int | None = None, keep_alive: str | int | None = None,
             think: bool | None = None, num_ctx: int | None = None) -> str:
        opts = {"temperature": temperature}
        if seed is not None:
            opts["seed"] = seed
        if num_predict is not None:
            opts["num_predict"] = num_predict
        if num_ctx is not None:
            opts["num_ctx"] = num_ctx
        payload = {"model": model, "messages": messages, "stream": False, "options": opts}
        if schema is not None:
            payload["format"] = schema
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if think is not None:
            payload["think"] = think
        out = self._post("/api/chat", payload)
        content = (out.get("message") or {}).get("content", "")
        self.last_done_reason = out.get("done_reason")
        _debug("chat", content)
        return content

    def chat_full(self, model: str, messages: list[dict], *, options: dict | None = None,
                  top_logprobs: int = 0, keep_alive: str | int | None = None, think: bool | None = None) -> dict:
        """Raw /api/chat response (content plus per-token logprobs when top_logprobs > 0)."""
        payload = {"model": model, "messages": messages, "stream": False, "options": dict(options or {})}
        if top_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if think is not None:
            payload["think"] = think
        return self._post("/api/chat", payload)

    def unload(self, model: str) -> None:
        try:
            self._post("/api/generate", {"model": model, "keep_alive": 0})
        except LLMError:
            pass


def brace_subscripts(latex: str) -> str:
    """Models write `F_friction` for the name F_{friction} (LaTeX would read F_f * riction), and
    `T_h_K` for one name. In model-written LaTeX a bare multi-letter or chained subscript is one
    name. Not applied to handwriting transcriptions, where `v_0t` really means v_0 * t."""
    import re
    t = latex or ""
    t = re.sub(r"_([A-Za-z0-9]+(?:_[A-Za-z0-9]+)+)", lambda m: "_{" + m.group(1).replace("_", "") + "}", t)
    return re.sub(r"_([A-Za-z]{2,})", r"_{\1}", t)


_LATEX_ESCAPE = re.compile(r"(?<!\\)\\(?=[A-Za-z])(?!u[0-9a-fA-F]{4})")


def parse_json(text: str) -> dict | None:
    """JSON from a model. Models write LaTeX inside JSON strings with single backslashes, so
    "\\frac" would decode as form-feed + "rac" and "\\theta" as tab + "heta". A backslash before a
    letter in model output is always LaTeX, never a JSON control escape, so it is doubled first."""
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < i:
        return None
    body = _LATEX_ESCAPE.sub(r"\\\\", t[i:j + 1])
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        try:
            return json.loads(t[i:j + 1])
        except json.JSONDecodeError:
            return None
