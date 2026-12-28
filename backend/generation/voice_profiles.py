"""Оценка независимых наблюдений до переноса по голосу."""

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import combinations

from backend.generation.speakers import _DIRECT, Json, _Evidence, _narrative

_PRESENT = re.compile(
    r"^(?:(?i:но|и|а|тогда|затем|однако|после этого)\s+)?"
    r"(?:(?i:он|она|они|герой|героиня)|[А-ЯЁ][а-яё]{2,})\s+"
    r"(?:(?i:не|уже|снова|наконец|сразу|вдруг)\s+){0,2}"
    r"(?i:[а-яё]{2,}(?:ет|ёт|ит|ют|ут|ат|ят)(?:ся)?)\b"
)
_ADDRESS = re.compile(
    r"[—–]|,\s*[а-яё-]+(?:\s+(?-i:[А-ЯЁ][а-яё-]+)){0,2}[.…]*$|"
    r"^(?:что|кто|где|почему|зачем|когда)\b|"
    r"\b(?:давай(?:те)?|пожалуйста|привет|слушай(?:те)?|"
    r"смотри(?:те)?|знаешь|знаете|мо[яиёею]|тво[яиёею]|вами|тобой|мной)\b",
    re.IGNORECASE,
)
_RELATIVE = r"(?i:брат|сестра|мать|отец|сын|дочь|муж|жена|бабушка|дедушка|мама|папа)"
_SUBJECT = rf"(?:(?i:он|она)|[А-ЯЁ][а-яё]+|(?:(?i:его|её|ее|их)\s+)?{_RELATIVE})"
_COMPLEX_SUBJECT = re.compile(
    rf"^(?:(?i:но|и|а|тогда|затем|однако)\s+)?"
    rf"(?:{_SUBJECT}\s+и\s+{_SUBJECT}|(?i:его|её|ее|их)\s+{_RELATIVE})\s+"
)


# @requirement REQ-FACT-013
def narrative(text: str) -> bool:
    text = text.strip()
    if _DIRECT.search(text) or _ADDRESS.search(text):
        return False
    # Проверяем сказуемое теми же правилами, что и после простого подлежащего.
    clause = _COMPLEX_SUBJECT.sub("Они ", text)
    return _narrative(clause) or bool(_PRESENT.match(clause))


def _independent(a: Json, b: Json) -> bool:
    return (
        a["segmentId"] != b["segmentId"]
        and (a["endMs"] <= b["startMs"] or b["endMs"] <= a["startMs"])
        and set(a["frameIds"]).isdisjoint(b["frameIds"])
    )


def repeated(rows: list[Json], check: Callable[[], None] = lambda: None) -> bool:
    for a, b in combinations(rows, 2):
        check()
        if _independent(a, b):
            return True
    return False


def _count(rows: list[Json], check: Callable[[], None]) -> int:
    """Нижняя оценка: не используем повторно ни время, ни кадр, ни ID."""
    frames: set[str] = set()
    ids: set[str] = set()
    end = -1
    for row in sorted(rows, key=lambda r: r["endMs"]):
        check()
        if (
            row["startMs"] >= end
            and row["segmentId"] not in ids
            and frames.isdisjoint(row["frameIds"])
        ):
            ids.add(row["segmentId"])
            frames.update(row["frameIds"])
            end = row["endMs"]
    # Первый фрагмент мог занять кадры сразу двух независимых фраз.
    if len(ids) == 1 and len(rows) > 2 and repeated(rows, check):
        return 2
    return len(ids)


@dataclass(frozen=True)
class Decision:
    direct: str = ""
    profile: str = ""
    narration: frozenset[str] = frozenset()
    block_pair: bool = False


def _dominates(count: int, total: int) -> bool:
    # Экспериментальная граница для групп с шумом, не для чистой пары.
    return count >= 6 and 5 * count >= 4 * total


def _story(row: Json, previous: Json | None) -> bool:
    text = row["text"].strip()
    if "contextRole" not in row:
        return narrative(text)
    if row["contextRole"] != "story":
        return False
    if (
        not text
        or _DIRECT.search(text)
        or _ADDRESS.search(text)
        or re.search(r"^[А-ЯЁ][а-яё-]+,\s", text)
        or re.match(r"(?i)^(да|нет|конечно|ладно|хорошо|спасибо|понятно)\b", text)
        or (previous and "?" in previous["text"])
    ):
        row["reason"] += " Есть признаки диалога."
        return False
    return True


# @requirement REQ-FACT-010
# @requirement REQ-FACT-013
def decisions(
    rows: list[Json], evidence: list[_Evidence], check: Callable[[], None]
) -> dict[str, Decision]:
    direct: dict[str, dict[str, list[Json]]] = defaultdict(lambda: defaultdict(list))
    stories: dict[str, list[Json]] = defaultdict(list)
    faces: dict[str, set[str]] = defaultdict(set)
    voices: dict[str, set[str]] = defaultdict(set)
    conflicts: set[str] = set()
    contextual = bool(rows and "contextRole" in rows[0])
    for i, (row, item) in enumerate(zip(rows, evidence, strict=True)):
        check()
        if not (label := row["voice"]):
            continue
        if row.get("competing"):
            conflicts.add(label)
        for face in item.moving.keys() | item.partial:
            faces[label].add(face)
            voices[face].add(label)
        if observed := row.get("observedFaceId"):
            direct[label][observed].append(row)
        elif (
            item.frames
            and not (item.unstable or item.partial or item.moving or item.competing)
            and _story(row, rows[i - 1] if i else None)
        ):
            stories[label].append(row)

    counts = {
        label: {face: _count(items, check) for face, items in by_face.items()}
        for label, by_face in direct.items()
    }
    result = {}
    for label in direct.keys() | stories.keys():
        check()
        scores = counts.get(label, {})
        total = sum(scores.values())
        story = _count(stories[label], check)
        noisy = label in conflicts or bool(scores if contextual else faces[label])
        # Конкуренция лиц исключает саму фразу, но не отменяет преобладание
        # независимых наблюдений в других фрагментах этой группы.
        if story >= 2 and (not noisy or _dominates(story, story + total)):
            confirmed = set()
            for row in stories[label]:
                check()
                if any(_independent(row, other) for other in stories[label]):
                    confirmed.add(row["segmentId"])
            result[label] = Decision(narration=frozenset(confirmed), block_pair=True)
            continue
        if not scores:
            continue
        best = max(scores, key=scores.__getitem__)
        hits = scores[best]
        # Подсказка для ручной проверки строже локального совпадения.
        blocked = (
            label in conflicts
            or len(faces[label]) > 2
            or any(len(voices[f]) > 1 for f in faces[label])
        )
        clean = len(scores) == 1 and (label not in conflicts or hits >= 2)
        rival = any(n >= 2 for f, n in scores.items() if f != best)
        if not clean and not _dominates(hits, total):
            result[label] = Decision(block_pair=blocked)
            continue
        transfer = (
            hits >= 2
            and not rival
            and (
                (label not in conflicts and faces[label] == {best})
                or _dominates(hits, total)
            )
            and (story < 2 or _dominates(hits, hits + story))
        )
        result[label] = Decision(best, best if transfer else "", block_pair=blocked)
    # Повторные прямые совпадения конкурируют и при запрете переноса
    # внутри своей группы. У рассказчика и выбросов нет прямой привязки.
    owners: dict[str, list[str]] = defaultdict(list)
    for label, decision in result.items():
        if decision.direct and counts[label][decision.direct] >= 2:
            owners[decision.direct].append(label)
    for labels in owners.values():
        check()
        if len(labels) > 1:
            for label in labels:
                result[label] = replace(result[label], profile="")
    return result
