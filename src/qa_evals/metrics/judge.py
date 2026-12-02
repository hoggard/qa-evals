from qa_evals.dataset import Case
from qa_evals.providers.base import Provider

RUBRIC = """Оцени ответ ассистента по шкале 1-5.

Критерии:
1. Верность: все факты подтверждаются контекстом.
2. Полнота: ответ содержит то, о чём спросили.
3. Формат: ответ соответствует требуемому формату.
4. Отсутствие выдумки: ничего, чего нет в контексте.

Вопрос: {question}
Контекст: {context}
Эталон: {expected}
Ответ модели: {answer}

Верни только число от 1 до 5.
"""


def build_judge_prompt(case: Case, answer: str) -> str:
    return RUBRIC.format(
        question=case.input,
        context=case.render_context(),
        expected=case.expected or "(нет эталона)",
        answer=answer,
    )


def judge_score(provider: Provider, case: Case, answer: str) -> int | None:
    """Заглушка на неделю 6: вызывает судью и парсит оценку.

    Включать только после калибровки: замерить согласие с ручной разметкой
    (Cohen's kappa) и убедиться, что оно выше 0.6.
    """
    result = provider.complete(case, build_judge_prompt(case, answer))
    digits = "".join(ch for ch in result.text if ch.isdigit())
    return int(digits[0]) if digits else None
