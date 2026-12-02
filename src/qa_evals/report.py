import json
from dataclasses import asdict

from qa_evals.runner import RunResult


def to_json(run: RunResult) -> str:
    payload = {
        "provider": run.provider,
        "model": run.model,
        "prompt_path": run.prompt_path,
        "repeat": run.repeat,
        "started_at": run.started_at,
        "summary": run.summary(),
        "results": [
            {
                "case_id": result.case_id,
                "passed_all": result.passed_all,
                "attempts": [asdict(attempt) for attempt in result.attempts],
            }
            for result in run.results
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _cell(text: str, limit: int = 70) -> str:
    flat = " ".join((text or "").split())
    if len(flat) > limit:
        flat = flat[: limit - 1] + "…"
    return flat.replace("|", "\\|")


def to_markdown(run: RunResult, dataset: str = "") -> str:
    summary = run.summary()
    lines = [
        "# Отчёт о прогоне eval",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Дата | {run.started_at} |",
        f"| Датасет | {dataset or '—'} |",
        f"| Провайдер | {run.provider} |",
        f"| Модель | {run.model} |",
        f"| Промпт | {run.prompt_path or '—'} |",
        f"| Повторов на кейс (k) | {run.repeat} |",
        "",
        "## Сводка",
        "",
        "| Метрика | Значение |",
        "|---|---|",
        f"| Кейсов | {summary['cases']} |",
        f"| pass@1 | {summary['pass@1']:.2f} |",
        f"| pass^k | {summary['pass^k']:.2f} |",
        f"| Доля успешных попыток | {summary['attempt_pass_rate']:.2f} |",
        f"| Латентность p95 | {summary['latency_p95_ms']:.2f} мс |",
        f"| Провалов | {summary['failures']} |",
        "",
    ]

    failures = run.failures()
    if failures:
        lines += [
            "## Разбор провалов",
            "",
            "| Кейс | Теги | Ожидание | Ответ |",
            "|---|---|---|---|",
        ]
        for result in failures[:20]:
            answer = result.attempts[-1].answer if result.attempts else ""
            lines.append(
                f"| {result.case_id} | {', '.join(result.tags) or '—'} | "
                f"{_cell(result.expected or '')} | {_cell(answer)} |"
            )
        lines += [
            "",
            "Тип каждого провала размечается по `docs/error-taxonomy.md`, "
            "затем заполняется `docs/report-template.md`.",
            "",
        ]
    else:
        lines += ["Провалов нет. Проверьте, что метрика действительно что-то различает.", ""]

    return "\n".join(lines)
