from dataclasses import dataclass
from typing import Protocol

from qa_evals.dataset import Case


@dataclass
class Completion:
    text: str
    tokens_in: int | None = None
    tokens_out: int | None = None


class Provider(Protocol):
    name: str

    def complete(self, case: Case, prompt: str) -> Completion:
        ...
