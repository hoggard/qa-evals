import json
from pathlib import Path

import pytest

from qa_evals.dataset import DatasetError, load_cases

SEED = Path("datasets/seed/cases.jsonl")


def test_seed_dataset_loads():
    cases = load_cases(SEED)
    assert len(cases) >= 20
    assert len({case.id for case in cases}) == len(cases)
    assert all(case.input.strip() for case in cases)


def test_duplicate_id_rejected(tmp_path):
    path = tmp_path / "dup.jsonl"
    row = {"id": "c-1", "input": "вопрос", "expected": "ответ"}
    path.write_text(
        json.dumps(row, ensure_ascii=False) + "\n" + json.dumps(row, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="дубликат"):
        load_cases(path)


def test_missing_expected_rejected(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"id": "c-1", "input": "вопрос"}), encoding="utf-8")
    with pytest.raises(DatasetError, match="expected"):
        load_cases(path)


def test_broken_json_reports_line(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text("{не json}\n", encoding="utf-8")
    with pytest.raises(DatasetError, match=":1"):
        load_cases(path)
