from qa_evals.dataset import Case
from qa_evals.metrics.text import check, normalize


def make_case(**kwargs) -> Case:
    base = {"id": "c-1", "input": "вопрос", "expected": "150 000"}
    base.update(kwargs)
    return Case(**base)


def test_contains_ignores_case_and_spaces():
    assert check("Лимит — 150\u00a0000 ₽.", make_case())


def test_contains_fails_on_wrong_value():
    assert not check("Лимит — 100 000 ₽.", make_case())


def test_exact_requires_full_match():
    case = make_case(expected="да", match="exact")
    assert check("Да", case)
    assert not check("Да, конечно", case)


def test_regex_match():
    case = make_case(expected=r"\d{3}\s?\d{3}", match="regex")
    assert check("номер 123 456", case)
    assert not check("номер 12", case)


def test_normalize_collapses_whitespace():
    assert normalize("  А  Б \n В ") == "а б в"
