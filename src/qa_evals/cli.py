import argparse
import sys
from pathlib import Path

from qa_evals.config import load_settings
from qa_evals.coverage import compute_coverage, render_coverage
from qa_evals.dataset import DatasetError, load_cases
from qa_evals.providers import build_provider
from qa_evals.report import to_json, to_markdown
from qa_evals.runner import run_cases
from qa_evals.triage import load_report, render_triage, triage_cases


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        cases = load_cases(args.dataset)
    except DatasetError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    tags: dict[str, int] = {}
    for case in cases:
        for tag in case.tags:
            tags[tag] = tags.get(tag, 0) + 1
    print(f"OK: {len(cases)} кейсов, {len(tags)} тегов")
    for tag, count in sorted(tags.items(), key=lambda item: -item[1]):
        print(f"  {tag}: {count}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        cases = load_cases(args.dataset)
    except DatasetError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1

    settings = load_settings(args.provider)
    provider = build_provider(
        args.provider, settings=settings, model=args.model, base_url=args.base_url
    )

    template = "{question}"
    if args.prompt:
        template = Path(args.prompt).read_text(encoding="utf-8")

    run = run_cases(
        cases=cases,
        provider=provider,
        prompt_template=template,
        repeat=args.repeat,
        prompt_path=args.prompt or "",
    )

    markdown = to_markdown(run, dataset=str(args.dataset))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(to_json(run), encoding="utf-8")

    summary = run.summary()
    print(f"Кейсов: {summary['cases']}, повторов: {summary['repeat']}")
    print(f"pass@1: {summary['pass@1']:.2f}, pass^k: {summary['pass^k']:.2f}")
    print(f"p95: {summary['latency_p95_ms']:.2f} мс, провалов: {summary['failures']}")
    print(f"Отчёт: {out}")
    if not args.prompt:
        print("ПОДСКАЗКА: промпт не передан, модель отвечала без инструкции и контекста.")
    return 0


def _cmd_triage(args: argparse.Namespace) -> int:
    path = Path(args.report)
    if not path.exists():
        print(f"ОШИБКА: отчёт не найден: {path}", file=sys.stderr)
        return 1
    report = load_report(path)
    rows = triage_cases(report)
    text = render_triage(report, rows)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"\nСохранено: {out}")
    return 0


def _cmd_coverage(args: argparse.Namespace) -> int:
    try:
        cases = load_cases(args.dataset)
    except DatasetError as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    text = render_coverage(compute_coverage(cases))
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Сохранено: {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qa-evals",
        description="Оценка качества LLM-ответов: датасет, прогон, отчёт",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="проверить датасет")
    validate.add_argument("--dataset", default="datasets/seed/cases.jsonl")
    validate.set_defaults(func=_cmd_validate)

    run = sub.add_parser("run", help="прогнать кейсы и собрать отчёт")
    run.add_argument("--dataset", default="datasets/seed/cases.jsonl")
    run.add_argument("--provider", choices=["fake", "openai", "ollama"], default="fake")
    run.add_argument("--model", default=None)
    run.add_argument("--base-url", default=None)
    run.add_argument(
        "--prompt", default=None, help="файл промпта, например prompts/v0/support_qa.txt"
    )
    run.add_argument("--repeat", type=int, default=1, help="k — число повторов на кейс")
    run.add_argument("--out", default="reports/run.md")
    run.add_argument("--json", default="reports/run.json")
    run.set_defaults(func=_cmd_run)

    triage = sub.add_parser("triage", help="разобрать отчёт: типы провалов и приоритеты")
    triage.add_argument("--report", default="reports/run.json")
    triage.add_argument("--out", default=None)
    triage.set_defaults(func=_cmd_triage)


    coverage = sub.add_parser("coverage", help="покрытие датасета: теги, дубли, перекосы")
    coverage.add_argument("--dataset", default="datasets/seed/cases.jsonl")
    coverage.add_argument("--out", default=None)
    coverage.set_defaults(func=_cmd_coverage)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)
