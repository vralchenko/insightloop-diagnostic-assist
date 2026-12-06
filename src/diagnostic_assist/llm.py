"""Zero-dependency HTTP LLM clients (Anthropic Messages & OpenAI-compatible).

Used optionally when ANTHROPIC_API_KEY or OPENAI_API_KEY is configured in the
environment. Tests and offline runs inject a fake client or leave it unset.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol


class LlmClient(Protocol):
    model_name: str

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str: ...


class AnthropicClient:
    def __init__(
        self,
        api_key: str,
        model_name: str = "claude-haiku-4-5",
        timeout_seconds: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        payload = {
            "model": self.model_name,
            "max_tokens": 512,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")


class OpenAiCompatibleClient:
    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 20.0,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        payload = {
            "model": self.model_name,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "content-type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def auto_llm_client(purpose: str = "fast") -> LlmClient | None:
    """Return a configured LLM client from environment variables, or None."""
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    if anthropic_key:
        default_model = "claude-sonnet-4-6" if purpose == "explain" else "claude-haiku-4-5"
        model = os.environ.get("DIAGNOSTIC_LLM_MODEL", default_model)
        return AnthropicClient(api_key=anthropic_key, model_name=model)

    openai_key = os.environ.get("OPENAI_API_KEY")
    if openai_key:
        model = os.environ.get("DIAGNOSTIC_LLM_MODEL", "gpt-4o-mini")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return OpenAiCompatibleClient(api_key=openai_key, model_name=model, base_url=base_url)

    return None
