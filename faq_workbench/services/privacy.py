"""Mask common personal contact details and numeric identifiers in chat data."""

import re

_EMAIL: re.Pattern[str] = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-zА-Яа-я]{2,}\b")
_PHONE: re.Pattern[str] = re.compile(r"(?<!\w)(?:\+?\d[\d \t().-]{8,}\d)(?!\w)")
_IDENTIFIER: re.Pattern[str] = re.compile(
    r"\b(ИНН|СНИЛС|паспорт(?:а)?)[ \t]*[:№]?[ \t]*\d(?:[ \t-]*\d){8,11}(?!\w)",
    re.IGNORECASE,
)


def redact_personal_data(text: str) -> str:
    text = _EMAIL.sub("[email]", text)
    text = _IDENTIFIER.sub(r"\1 [скрыто]", text)
    return _PHONE.sub("[телефон]", text).strip()
