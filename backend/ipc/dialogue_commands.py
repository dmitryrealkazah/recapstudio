"""Последняя успешная хронология для расшифровки, способа и назначений моделей."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event
from time import monotonic_ns
from typing import cast

from backend.cache.files import Files
from backend.cast import store
from backend.contracts import generation, ipc
from backend.generation.transcription import read_transcript_by_id
from backend.inference.local_api import targets
from backend.inference.server import ServerError
from backend.ipc import local_commands
from backend.project import ProjectFile

logger = logging.getLogger(__name__)
STAGES = {"events", "draft"}


@dataclass(frozen=True)
class Selection:
    project: ProjectFile
    transcript_id: str
    dialogue_id: str | None
    mode: generation.DialogueMode
    models: local_commands.Models = field(default_factory=dict)

    # @requirement REQ-GEN-016
    @property
    def key(self) -> str:
        identity = self.transcript_id.encode()
        if self.mode != "dialogue":
            identity += b"\0" + self.mode.encode()
        return local_commands.variant_key("dialogue", identity, self.models)


def selection(project: ProjectFile, fields: dict[str, object], read: bool) -> Selection:
    transcript = fields.pop("transcriptId", None)
    if not isinstance(transcript, str) or not transcript.strip() or "\0" in transcript:
        raise ValueError("Укажите идентификатор расшифровки")
    mode = fields.pop("mode", "dialogue")
    if mode != "dialogue" and mode != "multimodal" and mode != "characters":
        raise ValueError("Способ анализа: dialogue, multimodal или characters")
    dialogue = None
    if read and "dialogueId" in fields:
        value = fields.pop("dialogueId")
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError("Неверный идентификатор пересказа")
        dialogue = value
    models = targets(fields.pop("models", {}), STAGES)
    if fields:
        raise ValueError("Лишние параметры пересказа")
    return Selection(project, transcript, dialogue, mode, models)


# @requirement REQ-GEN-013
def original(choice: Selection) -> generation.Dialogue | None:
    files = Files(choice.project)
    files.index()
    data = files.get(choice.key)
    if data is None:
        return None
    transcript = read_transcript_by_id(choice.project, choice.transcript_id)
    if transcript is None:
        return None
    record = json.loads(data)
    if record.pop("models", {}) != choice.models:
        return None
    result: generation.Dialogue = record
    if (
        result["transcriptId"] != choice.transcript_id
        or result.get("mode", "dialogue") != choice.mode
        or (choice.dialogue_id and choice.dialogue_id != result["dialogueId"])
    ):
        return None
    # @requirement REQ-CAST-012
    if any("roles" in e for e in result.get("events", [])):
        from backend.generation.event_roles import valid

        if choice.mode != "characters":
            return None
        speech = cast(generation.Transcript, transcript)
        try:
            (version, annotations), voices = store.story_sources(choice.project, speech)
        except ValueError:
            return None
        if (
            version != result.get("castId")
            or result.get("voiceModel") != (voices.model if voices else None)
            or result.get("streamIndex") != (speech["streamIndex"] if voices else None)
            or not valid(
                result,
                {s["segmentId"]: s for s in speech["segments"]},
                annotations,
                voices,
            )
        ):
            return None
        return result
    if choice.mode == "characters" and (
        not result.get("castId") or result["castId"] != store.cast_id(choice.project)
    ):
        return None
    if choice.mode == "characters" and "voiceModel" in result:
        speech = cast(generation.Transcript, transcript)
        if result.get("streamIndex") != speech["streamIndex"]:
            return None
        segments = {s["segmentId"]: s for s in speech["segments"]}
        for event in result["events"]:
            rows = event.get("speakers", [])
            if [r["segmentId"] for r in rows] != event["segmentIds"]:
                return None
            for row in rows:
                segment = segments.get(row["segmentId"])
                if not segment or any(row.get(k) != v for k, v in segment.items()):
                    return None
    return result


# @requirement REQ-AUDIT-004
def read(choice: Selection) -> generation.Dialogue | None:
    from backend.ipc import audit_commands

    story = original(replace(choice, dialogue_id=None))
    if not story or not choice.dialogue_id or story["dialogueId"] == choice.dialogue_id:
        return story
    files = Files(choice.project)
    files.index()
    source = replace(choice, dialogue_id=story["dialogueId"])
    return audit_commands.corrected(files, source, story, choice.dialogue_id)


class Unavailable(ValueError):
    pass


# @requirement REQ-SCN-004
def _snapshot(files: Files, choice: Selection) -> tuple[bytes | None, dict[str, str]]:
    from backend.ipc import scene_commands

    previous = files.get(choice.key)
    if previous is None:
        return None, {}
    source = replace(choice, dialogue_id=json.loads(previous)["dialogueId"])
    return previous, scene_commands.versions(files, source)


# @requirement REQ-GEN-007
def run(
    choice: Selection,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    publish: Callable[[Path, Path], None],
    *,
    publish_first: Callable[[Path, Path], None] | None = None,
) -> generation.DialogueGenerated | ipc.Stopped | ipc.Failed:
    def progress(current: int, total: int) -> None:
        emit(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage="dialogue",
                current=current,
                total=total,
            )
        )

    project = choice.project
    transcript = None
    try:
        transcript = read_transcript_by_id(project, choice.transcript_id)
        if transcript is None:
            raise Unavailable(
                "Расшифровка устарела или удалена. Повторите распознавание."
            )
        if not transcript["segments"]:
            raise Unavailable("В расшифровке нет речи.")
        speech = cast(generation.Transcript, transcript)
        with store._edit_lock(project):
            files = Files(project)
            files.index()
            previous, versions = _snapshot(files, choice)
        options = local_commands.options(choice.models)
        started = monotonic_ns()
        # @requirement REQ-GEN-002
        # @requirement REQ-GEN-004
        if choice.mode == "characters":
            from backend.generation.visual_story import generate_visual_story

            try:
                catalog, voices = store.story_sources(project, speech)
            except ValueError as exc:
                raise ValueError(
                    f"{exc}. На вкладке «Персонажи» распознайте лица и оставьте хотя бы одну группу включённой."
                ) from exc
            result = generate_visual_story(
                project, speech, stop, progress, catalog, voices=voices, **options
            )
        elif choice.mode == "multimodal":
            from backend.generation.visual_story import generate_visual_story

            result = generate_visual_story(project, speech, stop, progress, **options)
        else:
            from backend.generation.dialogue import generate_dialogue

            result = generate_dialogue(speech, stop, progress, **options)
        if (
            result["transcriptId"] != choice.transcript_id
            or result.get("mode", "dialogue") != choice.mode
        ):
            raise ServerError("Пересказ: результат не соответствует запросу.")
        if not result["events"]:
            raise ServerError("Пересказ: модель не нашла событий за всю серию.")
        if not result["lines"]:
            raise ServerError("Пересказ: модель не составила сценарий по событиям.")
        result["mode"] = choice.mode
        result["elapsedMs"] = (monotonic_ns() - started) // 1_000_000

        # @requirement REQ-GEN-015
        def commit(pending: Path, final: Path) -> None:
            current, current_versions = _snapshot(files, choice)
            if current != previous:
                raise ValueError("Хронология изменилась во время восстановления.")
            if current_versions != versions:
                if any(
                    key.startswith("audit-")
                    and versions.get(key) != current_versions.get(key)
                    for key in versions.keys() | current_versions.keys()
                ):
                    raise ValueError(
                        "Проверка по речи изменилась во время восстановления хронологии."
                    )
                raise ValueError("Сцены изменились во время восстановления хронологии.")
            if read_transcript_by_id(project, choice.transcript_id) != transcript:
                raise Unavailable(
                    "Расшифровка изменилась во время восстановления сюжета."
                )
            # @requirement REQ-CAST-006
            if choice.mode == "characters" and (
                not result.get("castId") or result["castId"] != store.cast_id(project)
            ):
                raise ValueError(
                    "Каталог персонажей изменился. Повторите восстановление сюжета."
                )
            if stop.is_set():
                raise InterruptedError
            if previous is None and publish_first is not None:
                publish_first(pending, final)
            else:
                publish(pending, final)

        data = json.dumps({**result, **options}, ensure_ascii=False).encode()
        with store._edit_lock(project):
            files = Files(project)
            files.index()
            files.put(
                choice.key,
                data,
                stop=stop,
                publish=commit,
                fresh_slot=previous is None,
            )
        return generation.DialogueGenerated(
            type="event",
            event="dialogueGenerated",
            runId=run_id,
            stage="dialogue",
            dialogueId=result["dialogueId"],
        )
    except Exception as exc:
        # T44 может обнаружить подмену MKV до проверки при публикации.
        if (
            transcript is not None
            and not isinstance(exc, Unavailable)
            and not stop.is_set()
        ):
            try:
                current = read_transcript_by_id(project, choice.transcript_id)
            except Exception:
                logger.exception("Не удалось перепроверить расшифровку %s", run_id)
            else:
                if current != transcript:
                    exc = Unavailable(
                        "Расшифровка устарела или удалена. Повторите распознавание."
                    )
        if stop.is_set():
            return ipc.Stopped(
                type="event", event="stopped", runId=run_id, stage="dialogue"
            )
        logger.exception("Ошибка восстановления сюжета %s", run_id)
        code = "dialogueFailed"
        if isinstance(exc, Unavailable):
            code = "transcriptUnavailable"
        # T35 сообщает ошибки разбора тем же типом, что и сбои сервера.
        elif type(exc) is ServerError and str(exc).startswith("Пересказ:"):
            code = "invalidDialogue"
        return ipc.Failed(
            type="event",
            event="failed",
            runId=run_id,
            stage="dialogue",
            error=ipc.Error(
                code=code, stage="dialogue", message=str(exc) or type(exc).__name__
            ),
        )
