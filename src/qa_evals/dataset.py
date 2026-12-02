import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

Match = Literal["contains", "exact", "regex", "none"]


class Case(BaseModel):
    id: str
    input: str
    expected: str | None = None
    context: list[str] = Field(default_factory=list)
    match: Match = "contains"
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None

    @field_validator("id", "input")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("не может быть пустым")
        return value

    def render_context(self) -> str:
        return "\n---\n".join(self.context) if self.context else "(контекст не передан)"


class DatasetError(ValueError):
    pass


def load_cases(path: str | Path) -> list[Case]:
    file = Path(path)
    if not file.exists():
        raise DatasetError(f"датасет не найден: {file}")

    cases: list[Case] = []
    seen: set[str] = set()

    for number, raw in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{file.name}:{number} — невалидный JSON: {exc}") from exc
        try:
            case = Case.model_validate(payload)
        except ValidationError as exc:
            raise DatasetError(f"{file.name}:{number} — нарушена схема: {exc}") from exc
        if case.id in seen:
            raise DatasetError(f"{file.name}:{number} — дубликат id: {case.id}")
        if case.match != "none" and not case.expected:
            raise DatasetError(f"{file.name}:{number} — для match={case.match} нужен expected")
        seen.add(case.id)
        cases.append(case)

    if not cases:
        raise DatasetError(f"{file} — датасет пуст")
    return cases
