import zlib

from qa_evals.dataset import Case
from qa_evals.providers.base import Completion


class FakeProvider:
    """Детерминированный провайдер без сети.

    Каждый fail_every-й кейс (по crc32 от id) намеренно отвечает неправильно,
    чтобы отчёт содержал и успехи, и провалы.
    """

    name = "fake"
    model = "deterministic"

    def __init__(self, fail_every: int = 3) -> None:
        self.fail_every = max(1, fail_every)

    def complete(self, case: Case, prompt: str) -> Completion:
        if not case.expected:
            return Completion(text="")
        if zlib.crc32(case.id.encode("utf-8")) % self.fail_every == 0:
            return Completion(text="Не знаю. Обратитесь в поддержку.")
        return Completion(text=f"{case.expected}. Если нужны детали — уточните вопрос.")
