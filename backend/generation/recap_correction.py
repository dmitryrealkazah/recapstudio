"""Правка только однозначно найденной части исходного предложения."""

import re

from backend.contracts.generation import Transcript
from backend.generation.characters import has_label
from backend.generation.dialogue import Json
from backend.generation.fact_review import _sentences


def _independent_parts(sentence: str, fragment: str) -> list[str] | None:
    parts = re.split(
        r"(?:;|,\s*(?:а|но|и))\s+", sentence.rstrip(".!?…"), flags=re.IGNORECASE
    )
    remaining = [part for part in parts if part.casefold() != fragment.casefold()]
    if len(remaining) != len(parts) - 1:
        return None
    # Без разбора местоименных связей разрешаем оставить лишь простую пару
    # «подлежащее + сказуемое». Даже при явном подлежащем в «Вера его увидела»
    # замена соседней части может удалить единственное упоминание героя.
    for part in remaining:
        if not re.fullmatch(r"[а-яё]+\s+[а-яё]+", part, re.IGNORECASE):
            return None
        if re.search(
            r"\b(?:я|ты|мы|вы|он|она|оно|они|его|ему|им|их|её|ее|ей|ею|ими|"
            r"кто|что|котор(?:ый|ая|ое|ые)|друг(?:ой|ая|ое|ие)|один|одна|одни|"
            r"тот|та|то|те|этот|эта|это|эти|оба|обе|сам|сама|сами|"
            r"первый|первая|второй|вторая|последний|последняя)\b",
            part,
            re.IGNORECASE,
        ):
            return None
    return remaining


_CONTINUATION = re.compile(
    r"(?:что|чтобы|будто|словно|если|когда|хотя|пока|потому|поскольку|"
    r"котор\w*|где|куда|откуда|как|и|а|но|или|либо|зато|причём|причем)\b",
    re.IGNORECASE,
)


def _whole_quote(text: str) -> bool:
    # У распознанной самостоятельной фразы может не быть конечной точки.
    # Знаки обрыва не отрезаем и не дописываем соседнюю реплику.
    text = text.strip()
    if not text or not text[0].isupper() or has_label(text):
        return False
    if re.search(r'…|\.{2}|[«»“”"()\n\r]', text):
        return False
    body = re.sub(r"(?:\.|[!?]+)$", "", text)
    if not body or not body[-1].isalnum():
        return False
    if _CONTINUATION.match(body):
        return False
    # Не угадываем, является ли единственное слово после союза сказуемым.
    # Проверяем последнюю часть и при отсутствии запятой в расшифровке.
    words = re.findall(r"\w+", body)
    if any(_CONTINUATION.fullmatch(word) for word in words[-2:]):
        return False
    return not re.search(
        r"\b(?:не|(?:в|к|с|от|из|без|под|над|перед|об)о?|на|для|о|по|про)$",
        body,
        re.IGNORECASE,
    )


# @requirement REQ-FACT-007
def proposal(narrative: Json, rows: list[Json], row: Json, quote: str) -> Json | None:
    if not _whole_quote(quote) or not row["paragraph"] or row.get("ambiguous"):
        return None
    sentence = row["text"]
    fragment = row["claim"].rstrip(".!?…")
    lead = "В" if sentence.startswith(fragment) else "в"
    replacement = f"{lead} разговоре звучит: «{quote}»"
    if not fragment or fragment.casefold() == replacement.casefold():
        return None
    matches = list(
        re.finditer(
            r"(?<!\w)" + re.escape(fragment) + r"(?!\w)", sentence, re.IGNORECASE
        )
    )
    if len(matches) != 1:
        return None
    start, end = matches[0].span()
    # Каждая оставшаяся часть должна быть отдельным утверждением с явно
    # названным исполнителем или говорящим, а не продолжением сказуемого.
    remaining = _independent_parts(sentence, fragment)
    if remaining is None:
        return None
    for other in rows:
        if (other["paragraph"], other["sentence"]) != (
            row["paragraph"],
            row["sentence"],
        ) or other == row:
            continue
        part = other["claim"].rstrip(".!?…")
        subject = other.get("clauseSubject", "").strip()
        if not subject or not re.fullmatch(
            re.escape(subject) + r"\s+\w+", part, re.IGNORECASE
        ):
            return None
        explicit = [s for s in remaining if s.casefold() == part.casefold()]
        if len(explicit) != 1:
            return None
        remaining.remove(explicit[0])
    if remaining:
        return None
    p = row["paragraph"]
    original = narrative["recap"][p - 1]["text"]
    cursor = 0
    for s in _sentences(narrative):
        if s["paragraph"] != p:
            continue
        offset = original.index(s["text"], cursor)
        if s["sentence"] == row["sentence"] and s["text"] == sentence:
            return {
                "paragraph": p,
                "before": original,
                "after": original[: offset + start]
                + replacement
                + original[offset + end :],
            }
        cursor = offset + len(s["text"])
    raise ValueError("Исходное предложение изменилось.")


def usable(
    narrative: Json, verification: Json, rows: list[Json], speech: Transcript
) -> bool:
    """Не доверяем ранее сохранённой замене: строим её из одной исходной фразы."""
    edit = verification.get("proposal")
    row = verification["row"]
    key = verification["judgement"]["quoteId"]
    if not isinstance(edit, dict) or key not in row["segmentIds"]:
        return False
    quote = next((s["text"] for s in speech["segments"] if s["segmentId"] == key), "")
    return proposal(narrative, rows, row, quote) == edit


# @requirement REQ-GEN-015
# @requirement REQ-FACT-008
def corrected(
    narrative: Json, verification: Json, rows: list[Json], speech: Transcript
) -> Json:
    if not usable(narrative, verification, rows, speech):
        raise ValueError("Нет обоснованного предложения.")
    edit = verification["proposal"]
    recap = list(narrative["recap"])
    index = edit["paragraph"] - 1
    if recap[index]["text"] != edit["before"]:
        raise ValueError("Изменился исходный абзац.")
    recap[index] = {**recap[index], "text": edit["after"]}
    return {**verification, "recap": recap, "originalId": narrative["narrativeId"]}
