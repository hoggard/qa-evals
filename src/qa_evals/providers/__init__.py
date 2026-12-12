from qa_evals.config import Settings
from qa_evals.providers.base import Completion, Provider
from qa_evals.providers.fake import FakeProvider
from qa_evals.providers.openai_compat import OpenAICompatProvider

__all__ = ["Completion", "Provider", "FakeProvider", "OpenAICompatProvider", "build_provider"]

REMOTE_KINDS = {"openai", "ollama"}


def build_provider(
    kind: str,
    settings: Settings | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> Provider:
    if kind == "fake":
        return FakeProvider()
    if kind in REMOTE_KINDS:
        if settings is None:
            raise ValueError(f"для провайдера {kind} нужны настройки")
        resolved = model or settings.model
        if not resolved:
            raise ValueError(
                "не задана модель: укажите OLLAMA_MODEL в .env или передайте --model"
            )
        return OpenAICompatProvider(settings=settings, model=resolved, base_url=base_url)
    raise ValueError(f"неизвестный провайдер: {kind}")
