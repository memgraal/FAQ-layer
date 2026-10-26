"""Cheap deterministic gate for questions worth including in the FAQ corpus."""

import re
from dataclasses import dataclass

_PLATFORM_TERMS = {
    "сигнализац", "охранн", "датчик", "камер", "видеонаблюд", "домофон",
    "контроллер", "шлагбаум", "монтаж", "гарант", "доставк", "оплат",
    "заказ", "товар", "модел", "комплект", "возврат", "обмен", "сервис",
    "интернет", "приложен", "подключ", "компонент", "компанент",
    "провод", "кабел", "связ",
    "wifi", "wi-fi", "gsm", "шлейф", "хаб", "реле", "бренд",
    # Generic device terms let the question itself establish context. The
    # assistant answer must not be able to turn unrelated chat into an FAQ.
    "устройств", "телефон", "систем", "питан", "аккумулятор", "индикатор",
    "электрич", "запуска",
}
_GREETING_ONLY = re.compile(r"^(привет|здравствуйте|добрый (день|вечер|утро)|спасибо|ок|понятно)[!.? ]*$", re.I)
_SMALL_TALK_ONLY = re.compile(
    r"^(?:(?:привет|здравствуйте|добрый (?:день|вечер|утро))(?:[!,;:. ]+(?:как дела|как ты|что нового))?|"
    r"(?:как дела|как ты|что нового|спасибо|ок|понятно))[!.? ]*$",
    re.I,
)
_OFF_TOPIC_TERMS = ("погод", "фильм", "кино", "космос", "рецепт", "анекдот")


@dataclass(frozen=True)
class RelevanceDecision:
    relevant: bool
    score: int
    reason: str


def classify_relevance(question: str, answer: str = "") -> RelevanceDecision:
    """Filter greetings and unrelated chat before persistence or embeddings."""
    text = f"{question} {answer}".casefold()
    question_text = question.strip()
    if _GREETING_ONLY.fullmatch(question_text) or _SMALL_TALK_ONLY.fullmatch(question_text):
        return RelevanceDecision(False, 0, "greeting_only")

    question_lower = question_text.casefold()
    if any(term in question_lower for term in _OFF_TOPIC_TERMS):
        return RelevanceDecision(False, 0, "no_platform_signal")

    # Require the user's question to carry a platform signal. This prevents a
    # generic assistant answer mentioning a product from rescuing unrelated
    # questions such as movie or small-talk requests.
    question_hits = sum(1 for term in _PLATFORM_TERMS if term in question_lower)
    if question_hits == 0:
        return RelevanceDecision(False, 0, "no_platform_signal")
    answer_hits = sum(1 for term in _PLATFORM_TERMS if term in text and term not in question_lower)
    return RelevanceDecision(True, min(100, (question_hits + answer_hits) * 20), "platform_signal")
