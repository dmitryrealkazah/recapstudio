"""Проверка исходной хронологии. Отчёт и снимки правок делят одну запись."""

import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic_ns
from typing import TYPE_CHECKING, TypedDict, cast
from uuid import uuid4

from backend.cache.files import Files
from backend.cast import store
from backend.contracts import generation, ipc
from backend.generation.transcription import read_transcript_by_id
from backend.inference.local_api import targets
from backend.ipc import dialogue_commands, local_commands
from backend.project import ProjectFile

if TYPE_CHECKING:
    from backend.generation.audit import Decision, Finding

logger = logging.getLogger(__name__)


class Report(TypedDict):
    auditId: str
    dialogueId: str
    elapsedMs: int
    rows: list["Finding"]
    decisions: list["Decision"]
    correctedId: str | None


class Snapshot(TypedDict):
    accepted: list["Decision"]
    eventCount: int


class Record(TypedDict):
    auditModels: local_commands.Models
    report: Report
    copies: dict[str, Snapshot]


@dataclass(frozen=True)
class Selection:
    source: dialogue_commands.Selection
    models: local_commands.Models

    @property
    def key(self) -> str:
        identity = json.dumps([self.source.key, self.source.dialogue_id]).encode()
        return local_commands.variant_key("audit", identity, self.models)

    def inputs(self) -> tuple[generation.Dialogue, generation.Transcript]:
        story = dialogue_commands.original(self.source)
        speech = read_transcript_by_id(self.source.project, self.source.transcript_id)
        if not story or not story["events"] or not speech:
            raise ValueError("Исходная хронология недоступна. Обновите список.")
        return story, cast(generation.Transcript, speech)


def selection(project: ProjectFile, fields: dict[str, object]) -> Selection:
    if "dialogueId" not in fields or "mode" not in fields:
        raise ValueError("Укажите хронологию и способ анализа")
    models = targets(fields.pop("auditModels", {}), {"audit"})
    return Selection(dialogue_commands.selection(project, fields, True), models)


def _stored(files: Files, choice: Selection) -> Record | None:
    data = files.get(choice.key)
    if data is None:
        return None
    record: Record = json.loads(data)
    if (
        record["auditModels"] != choice.models
        or record["report"]["dialogueId"] != choice.source.dialogue_id
    ):
        raise ValueError("Отчёт не соответствует хронологии и настройкам")
    return record


def records(files: Files) -> Iterator[tuple[str, Record]]:
    for key in sorted(files.keys("audit")):
        data = files.get(key)
        if data is not None:
            yield key, json.loads(data)


# @requirement REQ-CAST-006
# @requirement REQ-AUDIT-004
def _apply(
    project: ProjectFile,
    story: generation.Dialogue,
    speech: generation.Transcript,
    rows: list["Finding"],
    decisions: object,
    identity: str,
) -> generation.Dialogue | None:
    from backend.generation.audit import apply

    sources = None
    if story.get("mode") == "characters" and "voiceModel" in story:
        catalog, voices = store.story_sources(project, speech)
        if (
            catalog[0] != story.get("castId")
            or not voices
            or voices.model != story["voiceModel"]
            or speech["streamIndex"] != story.get("streamIndex")
            or speech["transcriptId"] != story["transcriptId"]
        ):
            return None
        sources = voices.sources
        for event in story["events"]:
            if event.get("speakers") != [
                sources.get(sid) for sid in event["segmentIds"]
            ]:
                return None
    return apply(story, speech, rows, decisions, identity, sources=sources)


# @requirement REQ-AUDIT-004
def corrected(
    files: Files,
    source: dialogue_commands.Selection,
    story: generation.Dialogue,
    corrected_id: str,
) -> generation.Dialogue | None:
    for key, record in records(files):
        report = record["report"]
        if (
            report["dialogueId"] != source.dialogue_id
            or key != Selection(source, record["auditModels"]).key
        ):
            continue
        snapshot = record["copies"].get(corrected_id)
        if snapshot:
            speech = read_transcript_by_id(source.project, source.transcript_id)
            if speech is None:
                return None
            return _apply(
                source.project,
                story,
                cast(generation.Transcript, speech),
                report["rows"],
                snapshot["accepted"],
                corrected_id,
            )
    return None


# @requirement REQ-AUDIT-001
def read(choice: Selection) -> dict[str, object]:
    from backend.generation.audit import gaps

    with store._edit_lock(choice.source.project):
        story, speech = choice.inputs()
        files = Files(choice.source.project)
        files.index()
        record = _stored(files, choice)
    return {"gaps": gaps(story, speech), "report": record["report"] if record else None}


# @requirement REQ-AUDIT-003
# @requirement REQ-AUDIT-004
def save(choice: Selection, version: object, decisions: object) -> Report:
    project = choice.source.project
    with store._edit_lock(project):
        files = Files(project)
        files.index()
        record = _stored(files, choice)
        if not record or version != record["report"]["auditId"]:
            raise ValueError("Версия проверки изменилась. Откройте отчёт заново.")
        report = record["report"]
        story, speech = choice.inputs()
        candidate = uuid4().hex
        copy = _apply(project, story, speech, report["rows"], decisions, candidate)
        if copy is None:
            raise ValueError("Исходное сопоставление голосов недоступно.")
        report["decisions"] = cast(list["Decision"], decisions)
        accepted = [d for d in report["decisions"] if d["action"] == "accept"]
        accepted.sort(key=lambda d: d["index"])
        report["correctedId"] = None
        if accepted:
            for identity, snapshot in record["copies"].items():
                if snapshot["accepted"] == accepted:
                    report["correctedId"] = identity
                    break
            else:
                record["copies"][candidate] = Snapshot(
                    accepted=accepted, eventCount=len(copy["events"])
                )
                report["correctedId"] = candidate
        report["auditId"] = uuid4().hex

        def commit(pending: Path, final: Path) -> None:
            current = _stored(files, choice)
            if not current or current["report"]["auditId"] != version:
                raise ValueError("Версия проверки изменилась. Откройте отчёт заново.")
            if choice.inputs() != (story, speech):
                raise ValueError("Источник изменился во время сохранения.")
            pending.replace(final)

        files.put(
            choice.key, json.dumps(record, ensure_ascii=False).encode(), publish=commit
        )
        return report


# @requirement REQ-AUDIT-002
def run(
    choice: Selection,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    publish_first: Callable[[Path, Path], None],
) -> ipc.AuditReady | ipc.Stopped | ipc.Failed:
    def progress(current: int, total: int) -> None:
        emit(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage="audit",
                current=current,
                total=total,
            )
        )

    try:
        project = choice.source.project
        with store._edit_lock(project):
            story, speech = choice.inputs()
            files = Files(project)
            files.index()
            record = _stored(files, choice)
        if record is None:
            from backend.generation.audit import validate
            from backend.generation.audit_model import generate_audit

            started = monotonic_ns()
            rows = generate_audit(story, speech, choice.models, stop, progress)
            report = Report(
                auditId=uuid4().hex,
                dialogueId=story["dialogueId"],
                elapsedMs=(monotonic_ns() - started) // 1_000_000,
                rows=validate(rows, story, speech),
                decisions=[],
                correctedId=None,
            )
            record = Record(auditModels=choice.models, report=report, copies={})
            data = json.dumps(record, ensure_ascii=False).encode()

            def commit(pending: Path, final: Path) -> None:
                if _stored(files, choice) is not None:
                    raise ValueError("Проверка уже выполнена. Откройте отчёт заново.")
                if choice.inputs() != (story, speech):
                    raise ValueError("Источник изменился во время проверки.")
                publish_first(pending, final)

            with store._edit_lock(project):
                files = Files(project)
                files.index()
                files.put(choice.key, data, stop=stop, publish=commit, fresh_slot=True)
        return ipc.AuditReady(
            type="event",
            event="auditReady",
            runId=run_id,
            stage="audit",
            auditId=record["report"]["auditId"],
        )
    except Exception as exc:
        if stop.is_set():
            return ipc.Stopped(
                type="event", event="stopped", runId=run_id, stage="audit"
            )
        logger.exception("Ошибка проверки хронологии %s", run_id)
        return ipc.Failed(
            type="event",
            event="failed",
            runId=run_id,
            stage="audit",
            error=ipc.Error(
                code="auditFailed",
                stage="audit",
                message=str(exc) or type(exc).__name__,
            ),
        )
