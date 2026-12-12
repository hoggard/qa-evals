from typing import Any

import httpx

from qa_evals.config import Settings
from qa_evals.dataset import Case
from qa_evals.providers.base import Completion


class OpenAICompatProvider:
    """Работает с любым OpenAI-совместимым API: OpenAI, OpenRouter, vLLM, Ollama."""

    def __init__(
        self,
        settings: Settings,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.base_url = (base_url or settings.base_url).rstrip("/")
        self.api_key = settings.api_key
        self.model = model or settings.model
        self.temperature = settings.temperature
        self.timeout_s = settings.timeout_s
        self.max_tokens = settings.max_tokens
        self.reasoning_effort = settings.reasoning_effort
        self.name = f"openai-compat:{self.model}"

    def _payload(self, case: Case, prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": case.input},
            ],
        }
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        if self.reasoning_effort:
            # Ollama понимает "none" и не тратит время на chain-of-thought
            payload["reasoning_effort"] = self.reasoning_effort
        return payload

    def complete(self, case: Case, prompt: str) -> Completion:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        with httpx.Client(timeout=self.timeout_s) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                json=self._payload(case, prompt),
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

        usage = data.get("usage") or {}
        return Completion(
            text=data["choices"][0]["message"]["content"] or "",
            tokens_in=usage.get("prompt_tokens"),
            tokens_out=usage.get("completion_tokens"),
        )
