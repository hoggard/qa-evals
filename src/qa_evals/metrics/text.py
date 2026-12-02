import re

from qa_evals.dataset import Case


def normalize(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u2009", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().casefold()


def check(answer: str, case: Case) -> bool:
    """Локальные метрики без LLM: contains, exact, regex."""
    if case.match == "none":
        return True
    expected = case.expected or ""
    if case.match == "exact":
        return normalize(answer) == normalize(expected)
    if case.match == "regex":
        return re.search(expected, answer, flags=re.IGNORECASE | re.DOTALL) is not None
    return normalize(expected) in normalize(answer)
