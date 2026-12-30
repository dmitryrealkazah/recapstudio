"""Опоры ролей события: ответ модели не содержит привязок голоса."""

import re
from typing import Literal, NamedTuple

from backend.cast.store import StorySpeech
from backend.contracts.generation import (
    Dialogue,
    EventRoles,
    Participant,
    Segment,
    StoryEvent,
)
from backend.generation.characters import Annotations, visible
from backend.generation.dialogue import Json

GUIDE = """
В каждом событии дай roles: массив {role,source,value} или []. Только source из его sourceIds. Для F только actor (исполнитель действия), value — ID его рамки именно на этом F, не зрителя. Для S value — дословное упоминание участника в этой S: addressee (адресат), subject (о ком говорят), actor (кто действовал по словам героя). Не назначай говорящего. Не угадывай."""

_ROLES = ("addressee", "subject", "actor")
_LABEL = re.compile(r"\b(?:[pрvsfеe]\d+|speaker_?\d+)\b", re.IGNORECASE)
_PRONOUN = re.compile(
    r"я|мы|ты|вы|он[аои]?|меня|мне|мно[йю]|тебя|тебе|тобо[йю]|нас|нам[и]?|вас|вам[и]?|"
    r"н?(?:его|ему|им|её|ее|ей|ею|их|ими)|н[её]м|ней|них|себя|себе|собой|кто|кто-то",
    re.IGNORECASE,
)


class InvalidRole(ValueError):
    pass


class Hint(NamedTuple):
    role: Literal["addressee", "subject", "actor"]
    source: str
    value: str


def schema(ids: list[str]) -> Json:
    return {
        "type": "array",
        "maxItems": 8,
        "items": {
            "type": "object",
            "properties": {
                "role": {"type": "string", "enum": list(_ROLES)},
                "source": {"type": "string", "enum": ids},
                "value": {"type": "string", "minLength": 1, "maxLength": 80},
            },
            "required": ["role", "source", "value"],
            "additionalProperties": False,
        },
    }


def parse(raw: object, refs: list[str]) -> list[Hint]:
    # Проверяем до объединения: соседняя запись не может одолжить свой источник.
    if not isinstance(raw, list) or len(raw) > 8:
        raise InvalidRole
    hints = []
    for row in raw:
        if (
            not isinstance(row, dict)
            or row.keys() != {"role", "source", "value"}
            or row["role"] not in _ROLES
            or row["source"] not in refs
            or not isinstance(row["value"], str)
        ):
            raise InvalidRole
        hints.append(Hint(row["role"], row["source"], row["value"]))
    return hints


type Names = dict[str, tuple[str, str]]


def names(annotations: Annotations) -> Names:
    unique: Names = {}
    for faces in annotations.values():
        for face in faces:
            key = face["name"].casefold()
            person = (face["id"], face["name"])
            if key and unique.setdefault(key, person) != person:
                unique[key] = ("", "")
    return unique


def speech_roles(event: StoryEvent) -> EventRoles:
    roles: EventRoles = {"speaker": [], "addressee": [], "subject": [], "actor": []}
    sources = {s["segmentId"]: s for s in event.get("speakers", [])}
    if "speakers" in event and list(sources) != event["segmentIds"]:
        raise InvalidRole
    for sid in event["segmentIds"]:
        row = sources.get(sid)
        if row and (
            not row["reason"].strip()
            or row["basis"] not in ("direct", "profile", "unknown", "narrator")
            or (row["basis"] in ("direct", "profile")) != bool(row["faceId"])
            or (not row["faceId"] and row["name"])
            or (row["basis"] == "direct" and not row["frameIds"])
        ):
            raise InvalidRole
        roles["speaker"].append(
            Participant(
                sourceId=sid,
                basis=row["basis"] if row else "unknown",
                faceId=row["faceId"] if row else "",
                name=row["name"] if row else "",
                quote="",
                confirmed=bool(row and row["basis"] == "direct"),
            )
        )
    return roles


def _whole_mention(text: str, value: str, catalog: Names) -> bool:
    # Дефис внутри имени не разделяет людей, в отличие от тире перед репликой.
    literal = rf"(?<!\w)(?<!\w[-‐‑]){re.escape(value)}(?!\w)(?![-‐‑]\w)"
    spans = [m.span() for m in re.finditer(literal, text)]
    if not spans:
        return False
    # «Анна» может встречаться в той же фразе и отдельно, и в «Анна Петровна».
    short = value.casefold()
    for name in catalog:
        if short == name or short not in name:
            continue
        words = r"\s+".join(map(re.escape, name.split()))
        pattern = rf"(?<!\w){words}(?!\w)"
        for longer in re.finditer(pattern, text, re.IGNORECASE):
            spans = [
                (start, end)
                for start, end in spans
                if start < longer.start() or end > longer.end()
            ]
            if not spans:
                return False
    return True


# @requirement REQ-CAST-012
def resolve(
    event: StoryEvent,
    hints: list[Hint],
    segments: dict[str, Segment],
    annotations: Annotations,
    catalog: Names,
) -> EventRoles:
    roles = speech_roles(event)
    frames = {f["frameId"] for f in event.get("frames", [])}
    for row in event.get("speakers", []):
        segment = segments[row["segmentId"]]
        if any(row.get(k) != v for k, v in segment.items()):
            raise InvalidRole
    for role, key, value in dict.fromkeys(hints):
        if not 1 <= len(value) <= 80 or value.strip() != value:
            raise InvalidRole
        if key in frames:
            people = {p["id"]: p["name"] for p in visible(annotations, [key])}
            if role != "actor" or value not in people:
                raise InvalidRole
            roles[role].append(
                Participant(
                    sourceId=key,
                    basis="frame",
                    faceId=value,
                    name=people[value],
                    quote="",
                    confirmed=False,
                )
            )
            continue
        if key not in event["segmentIds"]:
            raise InvalidRole
        text = segments[key]["text"]
        if (
            _LABEL.search(value)
            or not any(c.isalpha() for c in value)
            or not _whole_mention(text, value, catalog)
        ):
            raise InvalidRole
        # Обращение не является сообщением о действии адресата.
        if role != "addressee" and re.match(rf"[\s—–-]*{re.escape(value)}\s*,", text):
            raise InvalidRole
        if role == "addressee" and value.casefold() in {
            "я",
            "меня",
            "мне",
            "мы",
            "нас",
            "нам",
        }:
            raise InvalidRole
        gid, name = (
            ("", "")
            if _PRONOUN.fullmatch(value)
            else catalog.get(value.casefold(), ("", ""))
        )
        for other, rows in roles.items():
            if (other == "addressee") == (role == "addressee"):
                continue
            if any(
                p["sourceId"] == key
                and (
                    (gid and gid == p["faceId"])
                    or value.casefold() == p["quote"].casefold()
                )
                for p in rows
            ):
                raise InvalidRole
        roles[role].append(
            Participant(
                sourceId=key,
                basis="phrase",
                quote=value,
                faceId=gid,
                name=name,
                confirmed=False,
            )
        )
    return roles


# @requirement REQ-CAST-012
def valid(
    story: Dialogue,
    segments: dict[str, Segment],
    annotations: Annotations,
    voices: StorySpeech | None,
) -> bool:
    catalog = names(annotations)
    try:
        for event in story["events"]:
            ids = event["segmentIds"]
            frames = [f["frameId"] for f in event.get("frames", [])]
            if (
                not set(ids).issubset(segments)
                or len(set(ids + frames)) != len(ids + frames)
                or any(not re.fullmatch(r"f(?:0|[1-9]\d*)", key) for key in frames)
                or any(
                    type(f["timeMs"]) is not int or f["timeMs"] < 0
                    for f in event.get("frames", [])
                )
                or event.get("characters") != visible(annotations, frames)
            ):
                return False
            if voices:
                if event.get("speakers") != [
                    voices.sources[k] for k in event["segmentIds"]
                ]:
                    return False
            elif "speakers" in event:
                return False
            roles = event["roles"]
            hints = []
            for role, rows in roles.items():
                if role not in ("speaker", *_ROLES):
                    return False
                for row in rows:
                    if type(row["confirmed"]) is not bool:
                        return False
                    if role != "speaker":
                        value = (
                            row["faceId"] if row["basis"] == "frame" else row["quote"]
                        )
                        hints.append(Hint(role, row["sourceId"], value))
            if roles != resolve(event, hints, segments, annotations, catalog):
                return False
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return True
