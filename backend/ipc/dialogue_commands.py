"""Последний успешный пересказ для каждой пары расшифровки и способа."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic_ns
from typing import cast

from backend.cache.files import Files
from backend.cast import store
from backend.contracts import generation, ipc
from backend.generation.transcription import read_transcript_by_id
from backend.inference.server import ServerError
from backend.project import ProjectFile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Selection:
    project: ProjectFile
    transcript_id: str
    dialogue_id: str | None
    mode: generation.DialogueMode

    # @requirement REQ-GEN-016
    @property
    def key(self) -> str:
        identity = self.transcript_id.encode()
        if self.mode != "dialogue":
            identity += b"\0" + self.mode.encode()
        return "dialogue-" + sha256(identity).hexdigest()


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
    if fields:
        raise ValueError("Лишние параметры пересказа")
    return Selection(project, transcript, dialogue, mode)


# @requirement REQ-GEN-013
def read(choice: Selection) -> generation.Dialogue | None:
    files = Files(choice.project)
    files.index()
    data = files.get(choice.key)
    if (
        data is None
        or read_transcript_by_id(choice.project, choice.transcript_id) is None
    ):
        return None
    result: generation.Dialogue = json.loads(data)
    if (
        result["transcriptId"] != choice.transcript_id
        or result.get("mode", "dialogue") != choice.mode
        or (choice.dialogue_id and choice.dialogue_id != result["dialogueId"])
    ):
        return None
    if choice.mode == "characters" and (
        not result.get("castId") or result["castId"] != store.cast_id(choice.project)
    ):
        return None
    return result


class Unavailable(ValueError):
    pass


# @requirement REQ-GEN-007
def run(
    choice: Selection,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    publish: Callable[[Path, Path], None],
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
        started = monotonic_ns()
        # @requirement REQ-GEN-002
        # @requirement REQ-GEN-004
        if choice.mode == "characters":
            from backend.generation.visual_story import generate_visual_story

            try:
                catalog = store.annotations(project)
            except ValueError as exc:
                raise ValueError(
                    f"{exc}. На вкладке «Персонажи» распознайте лица и оставьте хотя бы одну группу включённой."
                ) from exc
            result = generate_visual_story(project, speech, stop, progress, catalog)
        elif choice.mode == "multimodal":
            from backend.generation.visual_story import generate_visual_story

            result = generate_visual_story(project, speech, stop, progress)
        else:
            from backend.generation.dialogue import generate_dialogue

            result = generate_dialogue(speech, stop, progress)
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
            publish(pending, final)

        files = Files(project)
        files.index()
        files.put(
            choice.key,
            json.dumps(result, ensure_ascii=False).encode(),
            stop=stop,
            publish=commit,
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
