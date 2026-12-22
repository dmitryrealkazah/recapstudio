"""Подготовка частей до расчёта их времени и переносов строк."""

import re
from collections.abc import Iterator

_CLOSING = '»”"’)]}'
_OPENING = "«“„\"‘'([{"
_INITIAL = re.compile(r"(?:[А-ЯЁA-Z]\.)+")
_PREFIXES = {
    "г.",
    "ул.",
    "д.",
    "кв.",
    "стр.",
    "им.",
    "проф.",
    "акад.",
    "тов.",
    "рис.",
    "см.",
    "напр.",
    "пер.",
    "просп.",
    "обл.",
    "пос.",
    "ок.",
    "т.",
    "т.е.",
    "т.к.",
    "т.н.",
    "т.о.",
    "г-н.",
    "г-жа.",
}
_LINKS = {"а", "но", "и", "или", "что", "чтобы", "если", "когда", "пока", "где"}
_PREPOSITIONS = {
    "в",
    "во",
    "к",
    "ко",
    "на",
    "за",
    "у",
    "от",
    "по",
    "с",
    "со",
    "из",
    "о",
    "для",
}


def _ends_sentence(previous: str, word: str, following: str) -> bool:
    last = word.rstrip(_CLOSING)
    if following in {"—", "–", "-"} and last != word:
        return False
    if last.endswith(("!", "?", "…", "...")):
        return True
    if not last.endswith("."):
        return False
    if last != word:
        return True
    starts_upper = following.lstrip(_OPENING)[:1].isupper()
    if _INITIAL.fullmatch(last.lstrip(_OPENING)) and starts_upper:
        return False
    if last == "г." and previous.isdecimal():
        return starts_upper
    if previous.lower() == "т." and last in {"д.", "п."}:
        return starts_upper
    if last.lower() in _PREFIXES or (previous.lower() == "т." and last in {"е.", "к."}):
        return False
    if last.lower() in {
        "др.",
        "т.д.",
        "т.п.",
        "руб.",
        "млн.",
        "тыс.",
        "км.",
        "м.",
        "мин.",
        "ч.",
        "сек.",
        "е.",
        "к.",
        "п.",
    }:
        return starts_upper
    return True


def _priority(words: list[str], i: int, *, between_cues: bool = False) -> int:
    left, right = words[i - 1], words[i]
    if (
        left.rstrip(_CLOSING).endswith((",", ";", ":", "!", "?", "…", "."))
        or right == "—"
    ):
        if _INITIAL.fullmatch(left) or left.lower() in _PREFIXES:
            return 0
        return 4
    if left.lower() in _PREPOSITIONS | _LINKS:
        return 0
    for start in range(max(0, i - 2), i + 1):
        if " ".join(words[start : start + 3]).lower() == "так и не":
            return 3 if start == i else 0
    if right.lower() in _LINKS:
        return 3 if between_cues else 2
    if right.lower() in _PREPOSITIONS:
        return 2
    return 1


def _line_end(words: list[str], start: int, limit: int) -> int:
    end = start + 1
    length = len(words[start])
    while end < len(words) and length + 1 + len(words[end]) <= limit:
        length += 1 + len(words[end])
        end += 1
    return end


def _parts(words: list[str], limit: int) -> Iterator[str]:
    start = 0
    while start < len(words):
        first = _line_end(words, start, limit)
        end = _line_end(words, first, limit) if first < len(words) else first
        if end < len(words):
            # Выбираем последнюю сильную границу в пределах двух строк.
            end = max(
                range(start + 1, end + 1),
                key=lambda i: (_priority(words, i, between_cues=True), i),
            )
        yield " ".join(words[start:end])
        start = end


# @requirement REQ-SUB-004
def split_text(text: str, limit: int) -> list[str]:
    words = text.split()
    parts: list[str] = []
    start = 0
    for i, word in enumerate(words, 1):
        previous = words[i - 2] if i > 1 else ""
        if i == len(words) or _ends_sentence(previous, word, words[i]):
            parts.extend(_parts(words[start:i], limit))
            start = i
    return parts


# @requirement REQ-SUB-007
def wrap(text: str, limit: int) -> str:
    if len(text) <= limit or " " not in text:
        return text
    words = text.split()
    left = -1
    candidates = []
    for i in range(1, len(words)):
        left += len(words[i - 1]) + 1
        right = len(text) - left - 1
        # Сверхдлинное слово допустимо только на отдельной строке.
        overflow = max(
            0, left - limit if i > 1 else 0, right - limit if i < len(words) - 1 else 0
        )
        candidates.append((overflow, -_priority(words, i), abs(left - right), left))
    cut = min(candidates)[-1]
    return text[:cut] + "\n" + text[cut + 1 :]
