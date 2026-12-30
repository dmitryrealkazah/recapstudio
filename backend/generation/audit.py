"""Проверка покрытия речи и применение решений автора без запуска модели."""

from copy import deepcopy
from typing import Literal, NotRequired, TypedDict, cast, get_args

from backend.contracts.generation import (
    Dialogue,
    FrameRef,
    SpeechSource,
    StoryEvent,
    Transcript,
)
from backend.generation import characters
from backend.generation.event_roles import speech_roles
from backend.generation.visual_story import _event_time

Status = Literal[
    "covered", "merged", "repeat", "minor", "uncertain", "missing", "conflict"
]


class Finding(TypedDict):
    segmentIds: list[str]
    status: Status
    fact: str
    eventIds: list[str]
    text: str
    frames: NotRequired[list[FrameRef]]
    cutsBefore: NotRequired[list[str]]
    reason: NotRequired[str]
    checkedIds: NotRequired[list[str]]


class Decision(TypedDict):
    index: int
    action: Literal["accept", "reject"]
    text: NotRequired[str]


# @requirement REQ-AUDIT-001
def gaps(story: Dialogue, speech: Transcript) -> list[list[str]]:
    linked = {sid for event in story["events"] for sid in event["segmentIds"]}
    groups: list[list[str]] = []
    current: list[str] = []
    for segment in speech["segments"]:
        sid = segment["segmentId"]
        if sid in linked:
            current = []
        else:
            if not current:
                groups.append(current)
            current.append(sid)
    return groups


def _ids(value: object) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("Ожидался список идентификаторов.")
    if len(set(value)) != len(value):
        raise ValueError("Повтор ссылки в строке отчёта.")
    return value


# @requirement REQ-AUDIT-002
def validate(
    rows: object, story: Dialogue, speech: Transcript, *, contradictions: bool = False
) -> list[Finding]:
    if not isinstance(rows, list) or story["transcriptId"] != speech["transcriptId"]:
        raise ValueError("Неверный отчёт или другая расшифровка.")
    expected = [s["segmentId"] for s in speech["segments"]]
    positions = {e["eventId"]: i for i, e in enumerate(story["events"])}
    covered: list[str] = []
    previous: list[str] = []
    seen: set[str] = set()
    for row in rows:
        fields = Finding.__required_keys__ | (
            Finding.__optional_keys__ if contradictions else set()
        )
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError("Неверные поля строки отчёта.")
        segments = _ids(row["segmentIds"])
        events = _ids(row["eventIds"])
        status, fact, text = row["status"], row["fact"], row["text"]
        if (
            (not segments and not contradictions)
            or status not in get_args(Status)
            or not isinstance(fact, str)
            or not fact.strip()
            or not isinstance(text, str)
        ):
            raise ValueError("Неверная группа фраз, статус или описание факта.")
        if any(e not in positions for e in events) or events != sorted(
            events, key=positions.__getitem__
        ):
            raise ValueError("Неверные ссылки на события или их порядок.")
        if (
            (status in ("covered", "merged") and not events)
            or (status == "missing" and events)
            or (status == "conflict" and len(events) != 1)
        ):
            raise ValueError("Ссылки на события не соответствуют статусу.")
        if status in ("missing", "conflict"):
            if not text.strip():
                raise ValueError("Нет предложенного текста события.")
        elif text:
            raise ValueError("Для этого статуса нельзя предлагать правку.")

        if contradictions:
            from backend.generation.contradictions import check_evidence

            check_evidence(cast(Finding, row), story, speech)
            if not segments:
                continue
        # Несколько разных фактов могут относиться к одной и той же группе.
        if segments != previous:
            covered.extend(segments)
            previous = segments
            seen.clear()
        key = fact.strip()
        if key in seen:
            raise ValueError("Повтор факта в одной группе фраз.")
        seen.add(key)
    if covered != expected:
        raise ValueError("Группы должны покрывать всю расшифровку по порядку.")
    return cast(list[Finding], rows)


def _accepted(rows: list[Finding], decisions: object) -> dict[int, str]:
    if not isinstance(decisions, list) or not all(
        isinstance(d, dict) for d in decisions
    ):
        raise ValueError("Ожидался список решений.")
    seen: set[int] = set()
    replaced: set[str] = set()
    accepted: dict[int, str] = {}
    for decision in decisions:
        if decision.keys() - {"index", "action", "text"}:
            raise ValueError("Неверные поля решения.")
        index, action = decision.get("index"), decision.get("action")
        if (
            type(index) is not int
            or not 0 <= index < len(rows)
            or index in seen
            or action not in ("accept", "reject")
        ):
            raise ValueError("Неверный индекс, действие или повтор решения.")
        seen.add(index)
        row = rows[index]
        if row["status"] not in ("missing", "conflict"):
            raise ValueError("Для этой строки нет предложения.")
        if action == "reject":
            if "text" in decision:
                raise ValueError("Отклонение не может содержать правку.")
            continue
        text = decision.get("text", row["text"])
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Нужен непустой текст события.")
        if row["status"] == "conflict":
            target = row["eventIds"][0]
            if target in replaced:
                raise ValueError("Нельзя принять две замены одного события.")
            replaced.add(target)
        accepted[index] = text
    return accepted


# @requirement REQ-AUDIT-003
def apply(
    story: Dialogue,
    speech: Transcript,
    rows: list[Finding],
    decisions: object,
    dialogue_id: str,
    *,
    sources: dict[str, SpeechSource] | None = None,
    annotations: characters.Annotations | None = None,
    contradictions: bool = False,
) -> Dialogue:
    validate(rows, story, speech, contradictions=contradictions)
    accepted = _accepted(rows, decisions)
    result = deepcopy(story)
    result["dialogueId"] = dialogue_id
    result["lines"] = []
    events = result["events"]
    originals = {event["eventId"]: event for event in events}
    changed: list[StoryEvent] = []
    positions = {s["segmentId"]: i for i, s in enumerate(speech["segments"])}
    for index in sorted(accepted):
        row = rows[index]
        if row["status"] == "conflict":
            target = originals[row["eventIds"][0]]
            target["text"] = accepted[index]
            merged = set(target["segmentIds"]).union(row["segmentIds"])
            target["segmentIds"] = sorted(merged, key=positions.__getitem__)
            changed.append(target)
        else:
            event_id = f"audit-{index}"
            while event_id in originals:
                event_id += "-"
            events.append(
                StoryEvent(
                    eventId=event_id,
                    segmentIds=row["segmentIds"].copy(),
                    text=accepted[index],
                )
            )
            changed.append(events[-1])
        if contradictions and row["frames"]:
            target = changed[-1]
            target["frames"] = deepcopy(row["frames"])
            if story.get("mode") == "characters":
                if annotations is None:
                    raise ValueError("Нет исходных рамок.")
                target["characters"] = characters.visible(
                    annotations, [f["frameId"] for f in row["frames"]]
                )
        elif contradictions and story.get("mode") == "characters":
            changed[-1]["characters"] = []
    # @requirement REQ-CAST-006
    if story.get("mode") == "characters" and "voiceModel" in story:
        if sources is None:
            raise ValueError("Для правок нужны исходные основания речи.")
        for event in events:
            event["speakers"] = [sources[sid] for sid in event["segmentIds"]]
    # @requirement REQ-CAST-012
    if story.get("mode") == "characters" and any("roles" in e for e in story["events"]):
        for event in changed:
            event["roles"] = speech_roles(event)
    starts = {s["segmentId"]: s["startMs"] for s in speech["segments"]}
    events.sort(key=lambda event: _event_time(event, starts))
    return result
