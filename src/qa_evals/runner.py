import time
from dataclasses import dataclass, field
from datetime import datetime

from qa_evals.dataset import Case
from qa_evals.metrics.text import check
from qa_evals.providers.base import Provider


@dataclass
class Attempt:
    index: int
    answer: str
    passed: bool
    latency_ms: float


@dataclass
class CaseResult:
    case_id: str
    tags: list[str]
    expected: str | None
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def passed_all(self) -> bool:
        return all(a.passed for a in self.attempts)

    @property
    def passed_any(self) -> bool:
        return any(a.passed for a in self.attempts)


@dataclass
class RunResult:
    provider: str
    model: str
    prompt_path: str
    repeat: int
    started_at: str
    results: list[CaseResult]

    def _first_attempts(self) -> list[Attempt]:
        return [r.attempts[0] for r in self.results if r.attempts]

    def _all_attempts(self) -> list[Attempt]:
        return [a for r in self.results for a in r.attempts]

    def pass_at_1(self) -> float:
        first = self._first_attempts()
        return sum(a.passed for a in first) / len(first) if first else 0.0

    def pass_pow_k(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.passed_all for r in self.results) / len(self.results)

    def attempt_pass_rate(self) -> float:
        all_attempts = self._all_attempts()
        return sum(a.passed for a in all_attempts) / len(all_attempts) if all_attempts else 0.0

    def latency_p95_ms(self) -> float:
        values = sorted(a.latency_ms for a in self._all_attempts())
        if not values:
            return 0.0
        index = max(0, int(len(values) * 0.95) - 1)
        return values[index]

    def failures(self) -> list[CaseResult]:
        return [r for r in self.results if not r.passed_all]

    def summary(self) -> dict:
        return {
            "cases": len(self.results),
            "repeat": self.repeat,
            "pass@1": round(self.pass_at_1(), 4),
            "pass^k": round(self.pass_pow_k(), 4),
            "attempt_pass_rate": round(self.attempt_pass_rate(), 4),
            "latency_p95_ms": round(self.latency_p95_ms(), 1),
            "failures": len(self.failures()),
        }


def render_prompt(template: str, case: Case) -> str:
    return template.replace("{context}", case.render_context()).replace("{question}", case.input)


def run_cases(
    cases: list[Case],
    provider: Provider,
    prompt_template: str = "{question}",
    repeat: int = 1,
    prompt_path: str = "",
) -> RunResult:
    results: list[CaseResult] = []

    for case in cases:
        prompt = render_prompt(prompt_template, case)
        result = CaseResult(case_id=case.id, tags=list(case.tags), expected=case.expected)
        for index in range(repeat):
            started = time.perf_counter()
            completion = provider.complete(case, prompt)
            latency_ms = (time.perf_counter() - started) * 1000
            result.attempts.append(
                Attempt(
                    index=index,
                    answer=completion.text,
                    passed=check(completion.text, case),
                    latency_ms=latency_ms,
                )
            )
        results.append(result)

    return RunResult(
        provider=provider.name,
        model=getattr(provider, "model", "-"),
        prompt_path=prompt_path,
        repeat=repeat,
        started_at=datetime.now().isoformat(timespec="seconds"),
        results=results,
    )
