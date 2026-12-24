"""Проверка персонажей и линий для одной версии пересказа."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic_ns
from typing import Any, cast
from uuid import uuid4

from backend.cache.files import Files, project_lock
from backend.cast import store
from backend.contracts import generation, ipc
from backend.generation.transcription import read_transcript_by_id
from backend.inference.local_api import targets
from backend.ipc import (
    cast_commands,
    local_commands,
    narrative_commands,
    scene_commands,
)
from backend.project import ProjectFile

logger = logging.getLogger(__name__)
STAGES = {"states", "arcs"}


@dataclass(frozen=True)
class Selection:
    narrative: narrative_commands.Selection
    narrative_id: str
    models: local_commands.Models
    film: str | None

    @property
    def project(self) -> ProjectFile:
        return self.narrative.analysis.source.project

    # @requirement REQ-LLM-003
    @property
    def key(self) -> str:
        identity = json.dumps(
            [self.narrative.key, self.narrative_id, self.film]
        ).encode()
        return local_commands.variant_key("continuity", identity, self.models)

    def check_film(self) -> None:
        if self.film != store.film_key(self.project):
            raise ValueError("MKV изменился. Откройте проект заново.")

    def inputs(
        self,
    ) -> tuple[
        generation.Dialogue,
        scene_commands.Analysis,
        generation.Transcript,
        dict[str, object],
    ]:
        self.check_film()
        choice = self.narrative.analysis
        story, analysis = choice.check()
        narrative = narrative_commands.stored(self.narrative)
        if (
            analysis is None
            or not narrative
            or narrative["narrativeId"] != self.narrative_id
            or not narrative["threads"]
        ):
            raise ValueError("Откройте актуальный пересказ с сюжетными линиями.")
        speech = read_transcript_by_id(self.project, choice.source.transcript_id)
        if speech is None:
            raise ValueError("Расшифровка устарела или удалена")
        return story, analysis, cast(generation.Transcript, speech), narrative


def selection(project: ProjectFile, fields: dict[str, object]) -> Selection:
    version = fields.pop("narrativeId", None)
    if not isinstance(version, str) or not version.strip() or "\0" in version:
        raise ValueError("Укажите версию пересказа")
    models = targets(fields.pop("continuityModels", {}), STAGES)
    return Selection(
        narrative_commands.selection(project, fields),
        version,
        models,
        cast_commands.source_key(project),
    )


def summaries(
    narrative: narrative_commands.Selection,
    version: str,
    records: dict[str, dict[str, Any]],
) -> list[dict[str, object]]:
    result = []
    if not records:
        return []
    film = cast_commands.source_key(narrative.analysis.source.project)
    for key, record in records.items():
        models = targets(record["continuityModels"], STAGES)
        if (
            key == Selection(narrative, version, models, film).key
            and record["analysisId"] == narrative.analysis.analysis_id
        ):
            result.append(
                {
                    "continuityModels": models,
                    "continuityId": record["continuityId"],
                    "elapsedMs": record["elapsedMs"],
                }
            )
    return result


def _stored(files: Files, choice: Selection) -> dict[str, Any] | None:
    data = files.get(choice.key)
    if data is None:
        return None
    record: dict[str, Any] = json.loads(data)
    if (
        record.pop("continuityModels") != choice.models
        or record["analysisId"] != choice.narrative.analysis.analysis_id
        or record["narrativeId"] != choice.narrative_id
    ):
        return None
    return record


# @requirement REQ-PLT-005
def read(choice: Selection) -> dict[str, object] | None:
    with project_lock(choice.project):
        if choice.film != cast_commands.source_key(choice.project):
            return None
        narrative = narrative_commands.read(choice.narrative)
        if not narrative or narrative["narrativeId"] != choice.narrative_id:
            return None
        files = Files(choice.project)
        files.index()
        return _stored(files, choice)


# @requirement REQ-PLT-005
def run(
    choice: Selection,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    publish_first: Callable[[Path, Path], None],
) -> ipc.ContinuityReady | ipc.Stopped | ipc.Failed:
    def progress(current: int, total: int) -> None:
        emit(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage="continuity",
                current=current,
                total=total,
            )
        )

    try:
        with project_lock(choice.project):
            story, analysis, speech, narrative = choice.inputs()
            files = Files(choice.project)
            files.index()
            record = _stored(files, choice)
        if record is None:
            from backend.generation.continuity import generate_continuity
            from backend.generation.narrative import Thread

            started = monotonic_ns()
            report = generate_continuity(
                analysis["scenes"],
                story,
                speech,
                cast(list[Thread], narrative["threads"]),
                choice.models,
                stop,
                progress,
            )
            record = {
                **report,
                "analysisId": analysis["analysisId"],
                "narrativeId": choice.narrative_id,
                "continuityId": uuid4().hex,
                "continuityModels": choice.models,
                "elapsedMs": (monotonic_ns() - started) // 1_000_000,
            }
            data = json.dumps(record, ensure_ascii=False).encode()

            def commit(pending: Path, final: Path) -> None:
                if _stored(files, choice) is not None:
                    raise ValueError("Проверка уже выполнена. Откройте отчёт заново.")
                if choice.inputs() != (story, analysis, speech, narrative):
                    raise ValueError("Источник изменился во время проверки.")
                publish_first(pending, final)

            with project_lock(choice.project):
                files = Files(choice.project)
                files.index()
                files.put(choice.key, data, stop=stop, publish=commit, fresh_slot=True)
        return ipc.ContinuityReady(
            type="event",
            event="continuityReady",
            runId=run_id,
            stage="continuity",
            continuityId=record["continuityId"],
        )
    except Exception as exc:
        if stop.is_set():
            return ipc.Stopped(
                type="event", event="stopped", runId=run_id, stage="continuity"
            )
        logger.exception("Ошибка проверки сюжета %s", run_id)
        return ipc.Failed(
            type="event",
            event="failed",
            runId=run_id,
            stage="continuity",
            error=ipc.Error(
                code="continuityFailed",
                stage="continuity",
                message=str(exc) or type(exc).__name__,
            ),
        )
