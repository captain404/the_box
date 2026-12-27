"""OpenAI-compatible chat client for vLLM, plus a scripted model for tests."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .util import truncate_text


def estimate_tokens(text: str) -> int:
    # Deliberately conservative.  The harness enforces a character budget, not a
    # KV-cache operation; this is only for choosing how much history to include.
    return max(1, len(text) // 4)


def _chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _models_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base + "/models"
    return base + "/v1/models"


@dataclass
class ModelClient:
    base_url: str
    model: str
    temperature: float = 0.8
    top_p: float = 0.95
    timeout: float = 180.0
    retries: int = 2

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float | None = None,
        stop: list[str] | None = None,
        reasoning_budget: int = 0,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        action_budget = max(1, int(max_tokens))
        reasoning_budget = max(0, int(reasoning_budget))
        total_budget = action_budget + reasoning_budget
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": total_budget,
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p,
            "stream": False,
        }
        template_kwargs: dict[str, Any] = {}
        if enable_thinking is not None:
            template_kwargs["enable_thinking"] = bool(enable_thinking)
        if reasoning_effort:
            template_kwargs["reasoning_effort"] = str(reasoning_effort)
        if template_kwargs:
            payload["chat_template_kwargs"] = template_kwargs
        if stop:
            payload["stop"] = stop
        data = json.dumps(payload).encode("utf-8")
        url = _chat_url(self.base_url)
        last_error = ""
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = response.read().decode("utf-8", "replace")
                parsed = json.loads(body)
                choice = (parsed.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                content = message.get("content")
                if isinstance(content, list):
                    content = "\n".join(
                        str(part.get("text", "")) if isinstance(part, dict) else str(part)
                        for part in content
                    )
                if content is None:
                    content = choice.get("text", "")
                reasoning = message.get("reasoning_content")
                if reasoning is None:
                    reasoning = message.get("reasoning")
                if isinstance(reasoning, list):
                    reasoning = "\n".join(
                        str(part.get("text", "")) if isinstance(part, dict) else str(part)
                        for part in reasoning
                    )
                if reasoning is None:
                    reasoning = ""
                return {
                    "ok": True,
                    "content": str(content),
                    "reasoning": str(reasoning),
                    "usage": parsed.get("usage", {}),
                    "finish_reason": choice.get("finish_reason"),
                    "max_tokens": total_budget,
                    "raw": parsed,
                }
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:2000]
                last_error = f"HTTP {exc.code}: {detail}"
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            except json.JSONDecodeError as exc:
                last_error = f"invalid JSON from model server: {exc}"
            if attempt < self.retries:
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
        return {"ok": False, "error": truncate_text(last_error, 2000)}

    def ping(self) -> tuple[bool, str]:
        url = _models_url(self.base_url)
        try:
            with urllib.request.urlopen(url, timeout=5.0) as response:
                body = response.read().decode("utf-8", "replace")
            parsed = json.loads(body)
            names = [item.get("id") for item in parsed.get("data", []) if isinstance(item, dict)]
            return True, f"model server ok; models={names[:8]}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"


@dataclass
class ScriptedModel:
    responses: list[str] = field(default_factory=list)
    fallback: str = '{"action":"NOOP"}'
    calls: int = 0

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 512, **_: Any) -> dict[str, Any]:
        self.calls += 1
        if self.responses:
            content = self.responses.pop(0)
        else:
            content = self.fallback
        return {
            "ok": True,
            "content": content,
            "reasoning": "",
            "usage": {},
            "finish_reason": "stop",
        }

    def ping(self) -> tuple[bool, str]:
        return True, "scripted model"
