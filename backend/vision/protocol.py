"""Схемы llama-server и независимая проверка ответа Qwen."""

import json
from typing import Any

from backend.contracts import Candidate, Frames, Match, Selection, Sequence

type Json = dict[str, Any]

ROLES = ("direct", "reaction", "context")
IDENTITIES = ("supported", "uncertain", "irrelevant")
TEXT = {"type": "string", "minLength": 1}


def _object(**fields: Json) -> Json:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def match_schema(ids: list[str], frames: list[str]) -> Json:
    frame: Json = {"type": "string", "enum": frames}
    item = _object(
        id={"type": "string", "enum": ids},
        role={"type": "string", "enum": list(ROLES)},
        identity={"type": "string", "enum": list(IDENTITIES)},
        **{"from": frame, "to": frame, "evidence": TEXT},
    )
    return _object(matches={"type": "array", "items": item, "maxItems": len(ids)})


def sequence_schema(ids: list[str]) -> Json:
    item = _object(
        ids={
            "type": "array",
            "items": {"type": "string", "enum": ids},
            "minItems": 2,
            "maxItems": len(ids),
        },
        reason=TEXT,
    )
    return _object(sequences={"type": "array", "items": item})


def labels(candidate: Candidate) -> dict[str, int]:
    return {
        f"{candidate.candidate_id}_{i}": image.frame
        for i, image in enumerate(candidate.images, 1)
    }


def _unique(pairs: list[tuple[str, object]]) -> Json:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Повтор ключа JSON")
    return obj


def _items(text: str, name: str, fields: str) -> list[Json]:
    try:
        obj = json.loads(text, object_pairs_hook=_unique)
    except (json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Нужен корректный JSON") from error
    if (
        not isinstance(obj, dict)
        or set(obj) != {name}
        or not isinstance(obj[name], list)
    ):
        raise ValueError(f"Нужен объект с единственным массивом {name}")
    rows: list[Json] = obj[name]
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(fields.split()):
            raise ValueError(f"В {name} нужны только поля: {fields}")
        for key, value in row.items():
            if key == "ids":
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key}: нужна непустая строка")
            value.encode("utf-8")
    return rows


# @requirement REQ-SEL-003
def matches(text: str, candidates: tuple[Candidate, ...]) -> Selection:
    by_id = {c.candidate_id: c for c in candidates}
    result: dict[str, Match] = {}
    for row in _items(text, "matches", "id role identity from to evidence"):
        key = row["id"]
        if key not in by_id:
            raise ValueError(f"Неизвестный id. Допустимы: {', '.join(by_id)}")
        if key in result:
            raise ValueError(f"Повтор id {key} в matches")
        if row["role"] not in ROLES or row["identity"] not in IDENTITIES:
            raise ValueError(
                f"Для {key} нужны role из {ROLES}, identity из {IDENTITIES}"
            )
        candidate = by_id[key]
        frames = labels(candidate)
        for field in ("from", "to"):
            if row[field] not in frames:
                raise ValueError(f"{field} для {key}: допустимы {', '.join(frames)}")
        first, last = frames[row["from"]], frames[row["to"]]
        if not candidate.available.start <= first <= last < candidate.available.end:
            raise ValueError(f"Для {key} укажи from и to по порядку в пределах плана")
        result[key] = Match(
            key, Frames(first, last + 1), row["role"], row["identity"], row["evidence"]
        )
    return Selection(tuple(result.values()), ())


# @requirement REQ-EDIT-009
def sequences(text: str, shots: dict[str, str]) -> tuple[Sequence, ...]:
    result: dict[tuple[str, ...], Sequence] = {}
    for row in _items(text, "sequences", "ids reason"):
        ids = row["ids"]
        if not isinstance(ids, list) or len(ids) < 2:
            raise ValueError("ids: нужен массив из двух или более ID")
        if any(not isinstance(key, str) or key not in shots for key in ids):
            raise ValueError(f"ids: допустимы только {', '.join(shots)}")
        if len({shots[key] for key in ids}) != len(ids):
            raise ValueError("В ids нельзя повторять план, даже разными частями")
        order = tuple(ids)
        if order in result:
            raise ValueError("Не повторяй одинаковые последовательности ids")
        result[order] = Sequence(order, row["reason"])
    return tuple(result.values())
