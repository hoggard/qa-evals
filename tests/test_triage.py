from qa_evals.triage import render_triage, triage_cases


def make_report() -> dict:
    return {
        "provider": "ollama",
        "model": "qwen3.5:4b",
        "prompt_path": "prompts/v0/support_qa.txt",
        "repeat": 3,
        "results": [
            {
                "case_id": "c-001",
                "tags": ["card"],
                "expected": "150 000",
                "passed_all": True,
                "attempts": [{"passed": True, "answer": "150 000"} for _ in range(3)],
            },
            {
                "case_id": "c-002",
                "tags": ["fees"],
                "expected": "99",
                "passed_all": False,
                "attempts": [
                    {"passed": True, "answer": "99"},
                    {"passed": False, "answer": "Не знаю"},
                    {"passed": False, "answer": "Не знаю"},
                ],
            },
            {
                "case_id": "c-003",
                "tags": ["card"],
                "expected": "в мобильном приложении",
                "passed_all": False,
                "attempts": [{"passed": False, "answer": "через мобильное приложение"}] * 3,
            },
        ],
    }


def test_only_failures_returned():
    rows = triage_cases(make_report())
    assert [row.case_id for row in rows] == ["c-002", "c-003"]


def test_kinds():
    rows = {row.case_id: row for row in triage_cases(make_report())}
    assert rows["c-002"].kind == "плавающий"
    assert rows["c-003"].kind == "детерминированный"


def test_render_contains_summary_and_hints():
    report = make_report()
    text = render_triage(report, triage_cases(report))
    assert "Триаж прогона" in text
    assert "Детерминированный" in text
    assert "Плавающий" in text
    assert "docs/error-taxonomy.md" in text
