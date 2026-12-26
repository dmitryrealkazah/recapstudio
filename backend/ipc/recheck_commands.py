"""Отдельные ответы на вопросы к сохранённой хронологии."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic_ns
from typing import Any, cast
from uuid import uuid4

from backend.cache.files import Files, project_lock
from backend.cast import store
from backend.contracts import generation, ipc
from backend.generation.transcription import read_transcript_by_id
from backend.inference.local_api import Target, targets
from backend.ipc import (
    cast_commands,
    continuity_commands,
    dialogue_commands,
    narrative_commands,
    scene_commands,
)
from backend.project import ProjectFile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Question:
    event_id: str
    text: str
    visual: bool
    target: Target | None


@dataclass(frozen=True)
class Inputs:
    story: generation.Dialogue
    speech: generation.Transcript
    analysis: scene_commands.Analysis | None
    narrative: dict[str, object] | None
    continuity: dict[str, Any] | None


@dataclass(frozen=True)
class Selection:
    scenes: scene_commands.Selection
    narrative: narrative_commands.Selection | None
    narrative_id: str | None
    continuity: continuity_commands.Selection | None
    continuity_id: str | None
    film: str | None
    question: Question | None
    recheck_id: str | None

    @property
    def project(self) -> ProjectFile:
        return self.scenes.source.project

    def check_film(self) -> None:
        if self.film != store.film_key(self.project):
            raise ValueError("MKV изменился. Откройте проект заново.")

    # @requirement REQ-LLM-003
    @property
    def prefix(self) -> str:
        # Первая половина ключа отбирает версии без чтения кадров других
        # вариантов, вторая — уникальный ID каждого успешного запуска.
        versions = [
            self.film,
            self.scenes.key,
            self.scenes.analysis_id,
            self.narrative.key if self.narrative else None,
            self.narrative_id,
            self.continuity.key if self.continuity else None,
            self.continuity_id,
        ]
        return "recheck-" + sha256(json.dumps(versions).encode()).hexdigest()[:32]

    def inputs(self) -> Inputs | None:
        source = self.scenes.source
        analysis = None
        if self.scenes.analysis_id is None:
            story = dialogue_commands.read(source)
        else:
            story, analysis = self.scenes.check()
        if not story or not story["events"]:
            return None
        speech = read_transcript_by_id(self.project, source.transcript_id)
        if not speech:
            return None
        narrative = None
        if self.narrative:
            narrative = narrative_commands.stored(self.narrative)
            if not narrative or narrative["narrativeId"] != self.narrative_id:
                return None
        continuity = None
        if self.continuity:
            files = Files(self.project)
            files.index()
            # Уже под project_lock: read повторно захватил бы тот же замок.
            continuity = continuity_commands._stored(files, self.continuity)
            if not continuity or continuity["continuityId"] != self.continuity_id:
                return None
        return Inputs(
            story, cast(generation.Transcript, speech), analysis, narrative, continuity
        )


def _text(fields: dict[str, object], name: str) -> str:
    value = fields.pop(name, None)
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"Укажите {name}")
    return value


def selection(
    project: ProjectFile, fields: dict[str, object], method: str
) -> Selection:
    question = None
    identity = None
    if method == "generateRecheck":
        visual = fields.pop("visual", None)
        if not isinstance(visual, bool):
            raise ValueError("Укажите способ проверки")
        target = None
        if "target" in fields:
            target = targets({"target": fields.pop("target")}, {"target"})["target"]
        question = Question(
            _text(fields, "eventId"), _text(fields, "question"), visual, target
        )
    elif method == "recheck":
        identity = _text(fields, "recheckId")

    film = cast_commands.source_key(project)
    continuity = None
    continuity_id = None
    narrative = None
    narrative_id = None
    if "continuityId" in fields:
        continuity_id = _text(fields, "continuityId")
        continuity = continuity_commands.selection(project, fields)
        narrative = continuity.narrative
        narrative_id = continuity.narrative_id
        scenes = narrative.analysis
    elif "narrativeId" in fields:
        narrative_id = _text(fields, "narrativeId")
        narrative = narrative_commands.selection(project, fields)
        scenes = narrative.analysis
    elif "analysisId" in fields:
        scenes = scene_commands.selection(project, fields, method)
    else:
        if "dialogueId" not in fields or "mode" not in fields:
            raise ValueError("Укажите хронологию и способ анализа")
        scenes = scene_commands.Selection(
            dialogue_commands.selection(project, fields, True), None
        )
    if scenes.analysis_id and "\0" in scenes.analysis_id:
        raise ValueError("Неверная версия разбора")
    return Selection(
        scenes,
        narrative,
        narrative_id,
        continuity,
        continuity_id,
        film,
        question,
        identity,
    )


# @requirement REQ-REV-004
def read(choice: Selection) -> dict[str, object]:
    identity = choice.recheck_id
    empty: dict[str, object] = {"result": None} if identity else {"items": []}
    with project_lock(choice.project):
        if choice.film != cast_commands.source_key(choice.project):
            return empty
        try:
            if choice.inputs() is None:
                return empty
        except ValueError:
            return empty
        files = Files(choice.project)
        files.index()
        prefix = choice.prefix
        items = []
        for key in sorted(files.keys("recheck")):
            if not key.startswith(prefix) or (identity and key != prefix + identity):
                continue
            data = files.get(key)
            if data is None:
                continue
            record = json.loads(data)
            summary = record["summary"]
            if key != prefix + summary["recheckId"]:
                continue
            if identity:
                return {"result": {**record["answer"], **summary}}
            items.append(summary)
        return {"result": None} if identity else {"items": items}


# @requirement REQ-REV-004
def run(
    choice: Selection,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    publish_first: Callable[[Path, Path], None],
) -> ipc.RecheckReady | ipc.Stopped | ipc.Failed:
    def progress(current: int, total: int) -> None:
        emit(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage="recheck",
                current=current,
                total=total,
            )
        )

    try:
        from backend.generation.recheck import generate_recheck

        question = choice.question
        assert question is not None
        with project_lock(choice.project):
            choice.check_film()
            inputs = choice.inputs()
            if inputs is None:
                raise ValueError("Источники проверки устарели.")
            if not any(
                e["eventId"] == question.event_id for e in inputs.story["events"]
            ):
                raise ValueError("Нет такого события в хронологии.")
        started = monotonic_ns()
        answer = generate_recheck(
            choice.project,
            inputs.story,
            inputs.speech,
            question.event_id,
            question.text,
            question.visual,
            question.target,
            cast(dict[str, Any] | None, inputs.analysis),
            inputs.narrative,
            inputs.continuity,
            stop,
            progress,
        )
        identity = uuid4().hex
        summary = {
            "recheckId": identity,
            "eventId": question.event_id,
            "question": question.text,
            "visual": question.visual,
            "target": question.target,
            "elapsedMs": (monotonic_ns() - started) // 1_000_000,
        }
        data = json.dumps(
            {"summary": summary, "answer": answer}, ensure_ascii=False
        ).encode()

        def commit(pending: Path, final: Path) -> None:
            choice.check_film()
            if choice.inputs() != inputs:
                raise ValueError("Источник изменился во время проверки.")
            publish_first(pending, final)

        with project_lock(choice.project):
            files = Files(choice.project)
            files.index()
            files.put(choice.prefix + identity, data, stop=stop, publish=commit)
        return ipc.RecheckReady(
            type="event",
            event="recheckReady",
            runId=run_id,
            stage="recheck",
            recheckId=identity,
        )
    except Exception as exc:
        if stop.is_set():
            return ipc.Stopped(
                type="event", event="stopped", runId=run_id, stage="recheck"
            )
        logger.exception("Ошибка проверки события %s", run_id)
        return ipc.Failed(
            type="event",
            event="failed",
            runId=run_id,
            stage="recheck",
            error=ipc.Error(
                code="recheckFailed",
                stage="recheck",
                message=str(exc) or type(exc).__name__,
            ),
        )
