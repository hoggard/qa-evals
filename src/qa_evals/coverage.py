import re
from collections import Counter
from dataclasses import dataclass, field

from qa_evals.dataset import Case

NEAR_DUP_THRESHOLD = 0.8


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


@dataclass
class Coverage:
    total: int
    by_tag: Counter
    by_match: Counter
    duplicates: list[tuple[str, str]]
    near_duplicates: list[tuple[str, str, float]]
    warnings: list[str] = field(default_factory=list)
    with_context: int = 0


def compute_coverage(cases: list[Case], near_threshold: float = NEAR_DUP_THRESHOLD) -> Coverage:
    by_tag = Counter(tag for case in cases for tag in case.tags)
    by_match = Counter(case.match for case in cases)

    token_sets = [(case.id, _tokens(case.input)) for case in cases]
    duplicates: list[tuple[str, str]] = []
    near: list[tuple[str, str, float]] = []

    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            left_id, left_tokens = token_sets[i]
            right_id, right_tokens = token_sets[j]
            if left_tokens == right_tokens:
                duplicates.append((left_id, right_id))
                continue
            score = _jaccard(left_tokens, right_tokens)
            if score >= near_threshold:
                near.append((left_id, right_id, round(score, 2)))

    warnings: list[str] = []
    if duplicates:
        warnings.append(f"точных дублей по формулировке: {len(duplicates)}")
    if near:
        warnings.append(f"похожих пар (Jaccard >= {near_threshold}): {len(near)}")

    if cases:
        biggest = by_tag.most_common(1)
        if biggest and len(by_tag) > 1 and biggest[0][1] / len(cases) > 0.4:
            warnings.append(
                f"перекос по тегам: «{biggest[0][0]}» — {biggest[0][1]} из {len(cases)}"
            )
        if len(cases) >= 50:
            small = [tag for tag, count in by_tag.items() if count < max(2, len(cases) * 0.03)]
            if small:
                warnings.append("редкие теги: " + ", ".join(sorted(small)))

    return Coverage(
        total=len(cases),
        by_tag=by_tag,
        by_match=by_match,
        duplicates=duplicates,
        near_duplicates=near,
        warnings=warnings,
        with_context=sum(1 for case in cases if case.context),
    )


def render_coverage(cov: Coverage) -> str:
    lines = [
        "# Покрытие датасета",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Кейсов | {cov.total} |",
        f"| С контекстом | {cov.with_context} |",
        f"| Точных дублей | {len(cov.duplicates)} |",
        f"| Похожих пар | {len(cov.near_duplicates)} |",
        "",
        "## По тегам",
        "",
        "| Тег | Кейсов | Доля |",
        "|---|---|---|",
    ]
    for tag, count in cov.by_tag.most_common():
        share = count / cov.total if cov.total else 0
        lines.append(f"| {tag} | {count} | {share:.0%} |")

    lines += ["", "## По типу проверки", "", "| match | Кейсов |", "|---|---|"]
    for kind, count in cov.by_match.most_common():
        lines.append(f"| {kind} | {count} |")

    if cov.duplicates or cov.near_duplicates:
        lines += [
            "",
            "## Дубли и похожие",
            "",
            "| Кейс A | Кейс B | Похожесть |",
            "|---|---|---|",
        ]
        for left, right in cov.duplicates[:20]:
            lines.append(f"| {left} | {right} | 1.00 |")
        for left, right, score in cov.near_duplicates[:20]:
            lines.append(f"| {left} | {right} | {score:.2f} |")

    if cov.warnings:
        lines += ["", "## Предупреждения", ""]
        lines += [f"- {item}" for item in cov.warnings]

    lines.append("")
    return "\n".join(lines)
