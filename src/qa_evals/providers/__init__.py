from qa_evals.config import Settings
from qa_evals.providers.base import Completion, Provider
from qa_evals.providers.fake import FakeProvider
from qa_evals.providers.openai_compat import OpenAICompatProvider

__all__ = ["Completion", "Provider", "FakeProvider", "OpenAICompatProvider", "build_provider"]


def build_provider(
    kind: str,
    settings: Settings | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> Provider:
    if kind == "fake":
        return FakeProvider()
    if kind == "openai":
        if settings is None:
            raise ValueError("для провайдера openai нужны настройки")
        return OpenAICompatProvider(settings=settings, model=model, base_url=base_url)
    raise ValueError(f"неизвестный провайдер: {kind}")
