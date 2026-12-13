import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CaseTriage:
    case_id: str
    tags: list[str]
    failed: int
    total: int
    expected: str
    answers: list[str]

    @property
    def kind(self) -> str:
        if self.failed == self.total:
            return "детерминированный"
        return "плавающий"


def load_report(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def triage_cases(report: dict) -> list[CaseTriage]:
    rows: list[CaseTriage] = []
    for result in report.get("results", []):
        attempts = result.get("attempts", [])
        failed = sum(1 for attempt in attempts if not attempt.get("passed"))
        if not failed:
            continue
        answers: list[str] = []
        for attempt in attempts:
            text = (attempt.get("answer") or "").strip()
            if not attempt.get("passed") and text and text not in answers:
                answers.append(text)
        rows.append(
            CaseTriage(
                case_id=result.get("case_id", "?"),
                tags=list(result.get("tags") or []),
                failed=failed,
                total=len(attempts),
                expected=result.get("expected") or "",
                answers=answers,
            )
        )
    return rows


def _short(text: str, limit: int = 90) -> str:
    flat = " ".join((text or "").split())
    if len(flat) > limit:
        flat = flat[: limit - 1] + "…"
    return flat.replace("|", "\\|")


def render_triage(report: dict, rows: list[CaseTriage]) -> str:
    total_cases = len(report.get("results", []))
    repeat = report.get("repeat", 0)
    hard = [row for row in rows if row.failed == row.total]
    flaky = [row for row in rows if row.failed < row.total]
    tag_counter = Counter(tag for row in rows for tag in row.tags)

    hard_label = (
        f"Детерминированный (все {repeat} попыток провалены)"
        if repeat > 1
        else "Детерминированный (единственная попытка)"
    )
    lines = [
        "# Триаж прогона",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Провайдер | {report.get('provider', '—')} |",
        f"| Модель | {report.get('model', '—')} |",
        f"| Промпт | {report.get('prompt_path') or '— (не передан)'} |",
        f"| Повторов (k) | {repeat} |",
        f"| Кейсов | {total_cases} |",
        f"| Провалов | {len(rows)} |",
        "",
        "## Типы провалов",
        "",
        "| Тип | Сколько | Что значит |",
        "|---|---|---|",
        f"| {hard_label} | {len(hard)} | "
        "стабильная причина: промпт, данные или метрика |",
        f"| Плавающий (часть попыток успешна) | {len(flaky)} | "
        "нестабильность модели или шум метрики |",
        "",
    ]

    if tag_counter:
        lines += ["## По тегам", "", "| Тег | Провалов |", "|---|---|"]
        for tag, count in tag_counter.most_common():
            lines.append(f"| {tag} | {count} |")
        lines.append("")

    if rows:
        lines += [
            "## Кейсы",
            "",
            "| Кейс | Теги | Провалено | Ожидание | Первый неуспешный ответ |",
            "|---|---|---|---|---|",
        ]
        for row in sorted(rows, key=lambda item: (-item.failed, item.case_id)):
            first_answer = row.answers[0] if row.answers else ""
            lines.append(
                f"| {row.case_id} | {', '.join(row.tags) or '—'} | {row.failed}/{row.total} | "
                f"{_short(row.expected, 40)} | {_short(first_answer)} |"
            )
        lines.append("")

    lines += ["## Что делать дальше", ""]
    step = 1
    if hard:
        lines.append(
            f"{step}. Начните с детерминированных ({len(hard)} шт.): у каждого одна причина, "
            "чинится предсказуемо."
        )
        step += 1
    if flaky:
        lines.append(
            f"{step}. Плавающие ({len(flaky)} шт.) сначала откройте глазами: часто ответ верный, "
            "а метрика слишком строгая (падеж, синоним, порядок слов)."
        )
        step += 1
    if tag_counter:
        tag, count = tag_counter.most_common(1)[0]
        if len(rows) and count >= max(2, len(rows) // 2):
            lines.append(
                f"{step}. Больше половины провалов в теге «{tag}» ({count} из {len(rows)}) — "
                "начинайте с этого домена."
            )
            step += 1
    lines.append(f"{step}. Разметьте каждый провал по `docs/error-taxonomy.md` и правьте "
                 "один тип за итерацию.")
    lines.append("")
    lines.append("Подробный порядок — `docs/triage.md`.")
    return "\n".join(lines)
