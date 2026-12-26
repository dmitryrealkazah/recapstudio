"""Отдельный разбор с подсказками из памяти в порядке раскрытия."""

from collections.abc import Callable
from copy import deepcopy
from threading import Event

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json, _check
from backend.generation.narrative import generate_narrative
from backend.generation.scenes import generate_scenes
from backend.inference.local_api import Target

_LABELS = {
    "fact": "факт",
    "belief": "убеждение",
    "suspicion": "подозрение",
    "knowledge": "знание",
    "motive": "мотив",
    "plan": "намерение",
    "uncertain": "не подтверждено",
}


def _hint(fact: Json) -> str:
    people = ", ".join(fact["knownBy"]) or "не установлено"
    return f"{_LABELS[fact['kind']]} (кому известно: {people}): {fact['text']}"


def _hints(
    story: Dialogue, speech: Transcript, memory: Json, stop: Event
) -> dict[str, str]:
    ends = {s["segmentId"]: s["endMs"] for s in speech["segments"]}
    times = {
        e["eventId"]: max(
            [ends[s] for s in e["segmentIds"]]
            + [f["timeMs"] for f in e.get("frames", [])],
            default=-1,
        )
        for e in story["events"]
    }
    notes: dict[str, list[str]] = {}
    for fact in sorted(memory["facts"], key=lambda f: f["endMs"]):
        _check(stop)
        if (
            not set(fact["segmentIds"]) <= ends.keys()
            or not set(fact["eventIds"]) <= times.keys()
        ):
            raise ValueError("Нет источника факта.")
        # Факт из нескольких фраз не раскрываем у первой. Если речь пропущена
        # в хронологии, привязываем контекст к следующему моменту, не к прошлому.
        end = max([fact["endMs"], *(ends[s] for s in fact["segmentIds"])])
        available = [key for key, time in times.items() if time >= end]
        if not available:
            continue
        linked = [key for key in available if key in fact["eventIds"]]
        key = min(linked or available, key=times.__getitem__)
        notes.setdefault(key, []).append(_hint(fact))
    return {
        key: " К этому моменту, не ранее: " + "; ".join(rows)
        for key, rows in notes.items()
    }


# @requirement REQ-FACT-008
def generate_draft(
    story: Dialogue,
    speech: Transcript,
    memory: Json,
    models: dict[str, Target],
    stop: Event,
    progress: Callable[[int, int], None],
) -> Json:
    _check(stop)
    hints = _hints(story, speech, memory, stop)
    source = deepcopy(story)
    for event in source["events"]:
        event["text"] += hints.get(event["eventId"], "")
    offset = 2 * len(source["events"])
    scenes = generate_scenes(
        source,
        deepcopy(speech),
        stop,
        lambda n, total: progress(n, total + 3),
        models=models,
    )
    _check(stop)
    # Обзор T69 читает только заголовки и описания. Возвращаем обычные
    # сцены, а не технические подсказки, даже если модель опустила факт.
    overview = deepcopy(scenes)
    for scene in overview:
        for block in scene["blocks"]:
            for key in block["eventIds"]:
                scene["summary"] += hints.get(key, "")
    narrative = generate_narrative(
        overview, models, stop, lambda n, total: progress(offset + n, offset + total)
    )
    _check(stop)
    return {"scenes": scenes, **narrative}
