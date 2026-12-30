"""Пересказ по конкретной версии сцен; чтение не обращается к серверу."""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic_ns
from typing import Any, cast
from uuid import uuid4

from backend.cache.files import Files
from backend.cast import store
from backend.contracts import ipc
from backend.contracts.generation import Transcript
from backend.inference.local_api import targets
from backend.ipc import local_commands, scene_commands
from backend.project import ProjectFile

logger = logging.getLogger(__name__)
STAGES = {"threads", "plan", "recap"}


@dataclass(frozen=True)
class Selection:
    analysis: scene_commands.Selection
    models: local_commands.Models

    @property
    def key(self) -> str:
        identity = json.dumps([self.analysis.key, self.analysis.analysis_id]).encode()
        return local_commands.variant_key("narrative", identity, self.models)


def selection(project: ProjectFile, fields: dict[str, object]) -> Selection:
    models = targets(fields.pop("storyModels", {}), STAGES)
    return Selection(scene_commands.selection(project, fields, "narrative"), models)


# @requirement REQ-LLM-003
def summaries(
    analysis: scene_commands.Selection,
    records: dict[str, Any],
    checks: dict[str, dict[str, dict[str, Any]]],
) -> list[dict[str, object]]:
    from backend.ipc import continuity_commands

    result = []
    for key, record in records.items():
        models = targets(record["storyModels"], STAGES)
        choice = Selection(analysis, models)
        if key == choice.key:
            version = record["narrativeId"]
            reports = continuity_commands.summaries(
                choice, version, checks.get(version, {})
            )
            result.append(
                {
                    "storyModels": models,
                    "narrativeId": version,
                    **({"checks": reports} if reports else {}),
                    "elapsedMs": record["elapsedMs"],
                    "threadCount": len(record["threads"]),
                    "recapCount": len(record["recap"]),
                }
            )
    return result


# @requirement REQ-PLT-002
def read(choice: Selection) -> dict[str, object] | None:
    analysis = scene_commands.read(choice.analysis)
    if not analysis or analysis["analysisId"] != choice.analysis.analysis_id:
        return None
    return stored(choice)


def stored(choice: Selection) -> dict[str, object] | None:
    files = Files(choice.analysis.source.project)
    files.index()
    data = files.get(choice.key)
    if data is None:
        return None
    record: dict[str, object] = json.loads(data)
    if (
        record.pop("storyModels") != choice.models
        or record["analysisId"] != choice.analysis.analysis_id
    ):
        return None
    return record


# @requirement REQ-PLT-001
# @requirement REQ-PLT-002
def run(
    choice: Selection,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    publish: Callable[[Path, Path], None],
    *,
    publish_first: Callable[[Path, Path], None] | None = None,
) -> ipc.NarrativeReady | ipc.Stopped | ipc.Failed:
    def progress(current: int, total: int) -> None:
        emit(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage="narrative",
                current=current,
                total=total,
            )
        )

    try:
        from backend.generation import role_context
        from backend.generation.narrative import generate_narrative
        from backend.generation.scenes import validate_scenes
        from backend.generation.transcription import read_transcript_by_id

        project = choice.analysis.source.project
        story, analysis = choice.analysis.check(with_edits=True)
        if analysis is None:
            raise ValueError("Нет разбора для пересказа")
        # @requirement REQ-PLT-006
        options: dict[str, Any] = {}
        if role_context.enabled(story):
            validate_scenes(analysis["scenes"], story)
            speech = read_transcript_by_id(project, story["transcriptId"])
            if speech is None:
                raise ValueError("Расшифровка устарела или удалена")
            options["sources"] = role_context.sources(story, cast(Transcript, speech))
            options["edited"] = analysis["edited"]
            options["edit_fields"] = analysis.get("editFields")
        files = Files(project)
        files.index()
        previous = files.get(choice.key)
        started = monotonic_ns()
        narrative = generate_narrative(
            analysis["scenes"], choice.models, stop, progress, **options
        )
        version = uuid4().hex
        record = {
            **narrative,
            "elapsedMs": (monotonic_ns() - started) // 1_000_000,
            "analysisId": analysis["analysisId"],
            "narrativeId": version,
            "storyModels": choice.models,
        }
        data = json.dumps(record, ensure_ascii=False).encode()

        def commit(pending: Path, final: Path) -> None:
            if files.get(choice.key) != previous:
                raise ValueError("Пересказ уже изменился. Откройте его заново.")
            if previous is None and publish_first is not None:
                publish_first(pending, final)
            else:
                publish(pending, final)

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
        return ipc.NarrativeReady(
            type="event",
            event="narrativeReady",
            runId=run_id,
            stage="narrative",
            narrativeId=version,
        )
    except Exception as exc:
        if stop.is_set():
            return ipc.Stopped(
                type="event", event="stopped", runId=run_id, stage="narrative"
            )
        logger.exception("Ошибка пересказа %s", run_id)
        return ipc.Failed(
            type="event",
            event="failed",
            runId=run_id,
            stage="narrative",
            error=ipc.Error(
                code="narrativeFailed",
                stage="narrative",
                message=str(exc) or type(exc).__name__,
            ),
        )
