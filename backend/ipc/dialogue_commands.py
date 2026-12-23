"""Один опубликованный пересказ на расшифровку в кэше проекта."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import cast

from backend.cache.files import Files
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

    @property
    def key(self) -> str:
        return "dialogue-" + sha256(self.transcript_id.encode()).hexdigest()


def selection(project: ProjectFile, fields: dict[str, object], read: bool) -> Selection:
    transcript = fields.pop("transcriptId", None)
    if not isinstance(transcript, str) or not transcript.strip() or "\0" in transcript:
        raise ValueError("Укажите идентификатор расшифровки")
    dialogue = None
    if read and "dialogueId" in fields:
        value = fields.pop("dialogueId")
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError("Неверный идентификатор пересказа")
        dialogue = value
    if fields:
        raise ValueError("Лишние параметры пересказа")
    return Selection(project, transcript, dialogue)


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
    if result["transcriptId"] != choice.transcript_id or (
        choice.dialogue_id and choice.dialogue_id != result["dialogueId"]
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

    try:
        from backend.generation.dialogue import generate_dialogue

        project = choice.project
        transcript = read_transcript_by_id(project, choice.transcript_id)
        if transcript is None:
            raise Unavailable(
                "Расшифровка устарела или удалена. Повторите распознавание."
            )
        if not transcript["segments"]:
            raise Unavailable("В расшифровке нет речи.")
        # @requirement REQ-GEN-002
        result = generate_dialogue(
            cast(generation.Transcript, transcript), stop, progress
        )

        # @requirement REQ-GEN-015
        def commit(pending: Path, final: Path) -> None:
            if read_transcript_by_id(project, choice.transcript_id) != transcript:
                raise Unavailable(
                    "Расшифровка изменилась во время восстановления сюжета."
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
