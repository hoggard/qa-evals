from qa_evals.coverage import compute_coverage, render_coverage
from qa_evals.dataset import Case


def make_cases() -> list[Case]:
    return [
        Case(id="c-1", input="Какой лимит на снятие наличных?", expected="150 000", tags=["card"]),
        Case(id="c-2", input="какой лимит на снятие наличных", expected="150 000", tags=["card"]),
        Case(id="c-3", input="Сколько стоит обслуживание карты?", expected="99", tags=["fees"]),
    ]


def test_counts_by_tag():
    cov = compute_coverage(make_cases())
    assert cov.total == 3
    assert cov.by_tag["card"] == 2


def test_finds_exact_duplicates():
    cov = compute_coverage(make_cases())
    assert ("c-1", "c-2") in cov.duplicates


def test_render_contains_sections():
    text = render_coverage(compute_coverage(make_cases()))
    assert "# Покрытие датасета" in text
    assert "По тегам" in text
    assert "Предупреждения" in text
