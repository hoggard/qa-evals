import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    temperature: float
    timeout_s: float
    max_tokens: int | None = None
    reasoning_effort: str | None = None


def _max_tokens() -> int | None:
    raw = os.getenv("EVAL_MAX_TOKENS", "").strip()
    if not raw:
        return None
    value = int(raw)
    return value if value > 0 else None


def load_settings(provider: str = "openai") -> Settings:
    temperature = float(os.getenv("EVAL_TEMPERATURE", "0"))
    max_tokens = _max_tokens()

    if provider == "ollama":
        return Settings(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
            api_key="",
            model=os.getenv("OLLAMA_MODEL", "").strip(),
            temperature=temperature,
            timeout_s=float(os.getenv("EVAL_TIMEOUT_S", "300")),
            max_tokens=max_tokens or 300,
            reasoning_effort=os.getenv("OLLAMA_REASONING_EFFORT", "none"),
        )

    return Settings(
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        api_key=os.getenv("OPENAI_API_KEY", ""),
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=temperature,
        timeout_s=float(os.getenv("EVAL_TIMEOUT_S", "60")),
        max_tokens=max_tokens,
    )
