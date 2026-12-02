from qa_evals.dataset import load_cases
from qa_evals.providers.fake import FakeProvider
from qa_evals.runner import run_cases


def test_pass_k_is_between_zero_and_one():
    cases = load_cases("datasets/seed/cases.jsonl")
    run = run_cases(cases, FakeProvider(), repeat=3)
    summary = run.summary()
    assert summary["cases"] == len(cases)
    assert 0.0 <= summary["pass^k"] <= 1.0
    assert 0.0 <= summary["pass@1"] <= 1.0


def test_fake_provider_is_deterministic():
    cases = load_cases("datasets/seed/cases.jsonl")
    first = run_cases(cases, FakeProvider(), repeat=2).summary()
    second = run_cases(cases, FakeProvider(), repeat=2).summary()
    assert first["pass^k"] == second["pass^k"]


def test_fake_provider_produces_failures():
    cases = load_cases("datasets/seed/cases.jsonl")
    summary = run_cases(cases, FakeProvider(), repeat=1).summary()
    assert summary["failures"] > 0, "датасет должен содержать и успехи, и провалы"
