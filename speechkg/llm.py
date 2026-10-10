# Purpose: One interface to all language models (local Ollama, OpenRouter, Anthropic) with JSON parsing,
# retries, a disk cache and cost tracking.

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / "outputs" / ".llm_cache"


# Raised when a model call fails or returns no usable JSON.
class LLMError(RuntimeError):
    pass


# Read a Windows user environment variable set after this shell started.
def _windows_user_env(name: str) -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


# Parse JSON from a model reply, tolerating code fences and surrounding text.
def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise


# JSON-returning LLM client for Ollama, OpenRouter and Anthropic, with a response cache and cost tracking.
class LLM:
    def __init__(self, spec: str = "ollama:qwen2.5:7b-instruct", use_cache: bool = True,
                 ollama_url: str = "http://localhost:11434", num_ctx: int = 12288):
        self.backend, _, self.model = spec.partition(":")
        if self.backend not in ("ollama", "anthropic", "openrouter"):
            raise ValueError(f"Unknown LLM backend in {spec!r}")
        self.spec = spec
        self.use_cache = use_cache
        self.ollama_url = ollama_url
        self.num_ctx = num_ctx
        self._client = None
        self.cost_usd = 0.0

    # Call the model and return parsed JSON; retries and never caches answers missing the required key.
    def json(self, system: str, user: str, max_tokens: int = 4096, required: str | None = None) -> dict:
        key = hashlib.sha256(f"{self.spec}\n{system}\n{user}".encode()).hexdigest()[:32]
        path = CACHE_DIR / f"{key}.json"
        if self.use_cache and path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            if required is None or (isinstance(cached, dict) and required in cached):
                return cached

        last_err = None
        for attempt in range(3):
            prompt = user if attempt == 0 else (
                user + f'\n\nReturn ONLY one valid JSON object' + (f' with the key "{required}".' if required else "."))
            raw = self._complete(system, prompt, max_tokens)
            try:
                out = _parse_json(raw)
            except (json.JSONDecodeError, ValueError) as e:
                last_err = e
                continue
            if required and not (isinstance(out, dict) and required in out):
                last_err = ValueError(f'missing required key "{required}": {str(out)[:80]}')
                continue
            break
        else:
            raise LLMError(f"Model did not return valid JSON: {last_err}")

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out), encoding="utf-8")
        return out

    # Dispatch a request to the configured backend.
    def _complete(self, system: str, user: str, max_tokens: int) -> str:
        if self.backend == "ollama":
            return self._ollama(system, user, max_tokens)
        if self.backend == "openrouter":
            return self._openrouter(system, user, max_tokens)
        return self._anthropic(system, user, max_tokens)

    # OpenRouter chat-completions call with retries, cost tracking and empty-answer handling.
    def _openrouter(self, system: str, user: str, max_tokens: int) -> str:
        key = os.environ.get("OPENROUTER_API_KEY") or _windows_user_env("OPENROUTER_API_KEY")
        if not key:
            raise LLMError("Set OPENROUTER_API_KEY to use the openrouter backend.")
        body = {"model": self.model, "max_tokens": max(max_tokens, 16000), "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"}}
        err = None
        for attempt in range(4):
            try:
                r = requests.post("https://openrouter.ai/api/v1/chat/completions", json=body, timeout=600,
                                  headers={"Authorization": f"Bearer {key}", "X-Title": "SpeechKG research prototype"})
            except requests.RequestException as e:
                err = e
            else:
                if r.status_code == 200:
                    j = r.json()
                    self.cost_usd += float((j.get("usage") or {}).get("cost") or 0)
                    choice = j["choices"][0]
                    if choice.get("finish_reason") == "content_filter" or choice["message"].get("refusal"):
                        raise LLMError(f"Request declined by provider: {choice['message'].get('refusal')}")
                    content = choice["message"].get("content") or ""
                    if content.strip():
                        return content
                    body["max_tokens"] = min(body["max_tokens"] * 2, 64000)
                    err = RuntimeError(f"empty content (finish_reason={choice.get('finish_reason')})")
                    continue
                if r.status_code in (401, 402, 403):
                    raise LLMError(f"OpenRouter refused the request ({r.status_code}): {r.text[:200]}")
                err = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            time.sleep(2 ** attempt)
        raise LLMError(f"OpenRouter request failed: {err}")

    # Local Ollama chat call in JSON mode.
    def _ollama(self, system: str, user: str, max_tokens: int) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_ctx": self.num_ctx, "num_predict": max_tokens},
        }
        try:
            r = requests.post(f"{self.ollama_url}/api/chat", json=body, timeout=1800)
            r.raise_for_status()
        except requests.RequestException as e:
            raise LLMError(f"Ollama request failed ({e}). Is `ollama serve` running and "
                           f"`ollama pull {self.model}` done?") from e
        return r.json()["message"]["content"]

    # Claude API call via the Anthropic SDK with server-side refusal fallback.
    def _anthropic(self, system: str, user: str, max_tokens: int) -> str:
        import anthropic

        if self._client is None:
            self._client = anthropic.Anthropic()
        with self._client.beta.messages.stream(
            model=self.model,
            max_tokens=max(max_tokens, 16000),
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        ) as stream:
            msg = stream.get_final_message()
        if msg.stop_reason == "refusal":
            raise LLMError(f"Request declined: {getattr(msg.stop_details, 'category', None)}")
        return "".join(b.text for b in msg.content if b.type == "text")
