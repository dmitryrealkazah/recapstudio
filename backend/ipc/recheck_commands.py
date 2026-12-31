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
    insight_commands,
    narrative_commands,
    scene_commands,
)
from backend.ipc.insight_commands import text as _text
from backend.project import ProjectFile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Question:
    event_id: str
    text: str
    visual: bool
    target: Target | None
    options: dict[str, Any]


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
    insight: insight_commands.Request | None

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
            if (
                self.insight
                and self.insight.options.get("kind") == "draft"
                and "proposalId" not in self.insight.options
            ):
                story, analysis = self.scenes.check(with_edits=True)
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


def selection(
    project: ProjectFile, fields: dict[str, object], method: str
) -> Selection:
    question = None
    identity = None
    insight = insight_commands.request(fields, method)
    if method == "generateRecheck":
        visual = fields.pop("visual", None)
        if not isinstance(visual, bool):
            raise ValueError("Укажите способ проверки")
        target = None
        if "target" in fields:
            target = targets({"target": fields.pop("target")}, {"target"})["target"]
        question = Question(
            _text(fields, "eventId"),
            _text(fields, "question"),
            visual,
            target,
            insight_commands.question_options(fields, visual),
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
        insight,
    )


# @requirement REQ-REV-004
def read(choice: Selection, reader_stop: Event | None = None) -> dict[str, object]:
    identity = choice.insight.identity if choice.insight else choice.recheck_id
    empty: dict[str, object] = {"result": None} if identity else {"items": []}
    with project_lock(choice.project):
        if choice.film != cast_commands.source_key(choice.project):
            return empty
        try:
            inputs = choice.inputs()
            if inputs is None:
                return empty
        except ValueError:
            return empty
        if choice.insight:
            records = insight_commands.records(
                choice, identity, inputs=inputs, reader_stop=reader_stop
            )
            if identity:
                record = next(records, None)
                if address := choice.insight.options.get("claimFrame"):
                    if (
                        not record
                        or record["summary"]["kind"] != "draft"
                        or record["summary"].get("claimsVersion") != 1
                    ):
                        raise ValueError("Нет варианта с утверждениями.")
                    from backend.generation.recheck_frames import claim_frame

                    rows = record["answer"]["recap"]
                    if address["paragraph"] > len(rows):
                        raise ValueError("Нет абзаца.")
                    claims = rows[address["paragraph"] - 1]["claims"]
                    if address["claim"] > len(claims):
                        raise ValueError("Нет утверждения.")
                    claim = claims[address["claim"] - 1]
                    ref = next(
                        (
                            f
                            for f in claim["frames"]
                            if f["frameId"] == address["frameId"]
                        ),
                        None,
                    )
                    if not ref or claim["sourceId"] != address["sourceId"]:
                        raise ValueError("Кадр не относится к утверждению.")
                    frame = claim_frame(choice.project, ref, reader_stop or Event())
                    return {
                        "result": None,
                        "claimFrame": {**address, **frame, "insightId": identity},
                    }
                if (
                    record
                    and record["summary"]["kind"] == "facts"
                    and "story" in record["answer"]
                ):
                    # memoryId в IPC обозначает зависимость от другой записи.
                    # Сама память, как и прежде, открывается по insightId.
                    record["answer"].pop("memoryId")
                return {
                    "result": {**record["answer"], **record["summary"]}
                    if record
                    else None
                }
            return {"items": [record["summary"] for record in records]}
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
) -> ipc.RecheckReady | ipc.InsightReady | ipc.Stopped | ipc.Failed:
    stage = "insight" if choice.insight else "recheck"

    def progress(current: int, total: int) -> None:
        emit(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage=stage,
                current=current,
                total=total,
            )
        )

    try:
        question = choice.question
        if choice.insight:
            options = choice.insight.options
        else:
            assert question is not None
            options = question.options
        with project_lock(choice.project):
            choice.check_film()
            inputs = choice.inputs()
            if inputs is None:
                raise ValueError("Источники проверки устарели.")
            if question and not any(
                e["eventId"] == question.event_id for e in inputs.story["events"]
            ):
                raise ValueError("Нет такого события в хронологии.")
            saved = insight_commands.dependencies(choice, options, inputs)
        started = monotonic_ns()
        identity = uuid4().hex
        summary = options.copy()
        if question:
            from backend.generation.recheck import generate_recheck

            extras = saved.copy()
            for key in ("independent", "withDetail", "region"):
                if key in options:
                    extras["detail" if key == "withDetail" else key] = options[key]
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
                **extras,
            )
            prefix = choice.prefix
            summary.update(
                recheckId=identity,
                eventId=question.event_id,
                question=question.text,
                visual=question.visual,
                target=question.target,
            )
        else:
            answer = insight_commands.generate(
                choice, inputs, options, saved, stop, progress, memory_id=identity
            )
            prefix = insight_commands.prefix(
                choice, options["kind"] in insight_commands.NARRATIVE_KINDS
            )
            summary["insightId"] = identity
            if options["kind"] in insight_commands.DRAFT_CHECKS and (
                analysis_id := saved["draft"]["summary"].get("draftAnalysisId")
            ):
                summary["draftAnalysisId"] = analysis_id
            if options["kind"] == "draft" and "selection" in answer:
                if "proposalId" in options:
                    original = saved["draft"]["summary"]
                    for field in ("draftGoal", "modelsForDraft", "draftAnalysisId"):
                        if field in original:
                            summary[field] = original[field]
                summary["selectionVersion"] = 1
                if (
                    type(answer.get("claimsVersion")) is not int
                    or answer["claimsVersion"] != 1
                ):
                    raise ValueError("Нет версии утверждений.")
                summary["claimsVersion"] = 1
                if inputs.analysis and "proposalId" not in options:
                    summary["draftAnalysisId"] = inputs.analysis["analysisId"]
        summary["elapsedMs"] = (monotonic_ns() - started) // 1_000_000
        record: dict[str, Any] = {"summary": summary, "answer": answer}
        if options.get("kind") in ("facts", "draft") and "storyDigest" in answer:
            record["storyBinding"] = insight_commands.story_binding(
                choice, saved, record
            )
        if options.get("kind") in (
            *insight_commands.NARRATIVE_KINDS,
            *insight_commands.DRAFT_CHECKS,
        ):
            record["binding"] = insight_commands.binding(inputs, saved, record)
        data = json.dumps(record, ensure_ascii=False).encode()

        # @requirement REQ-FACT-008
        def commit(pending: Path, final: Path) -> None:
            choice.check_film()
            if (
                choice.inputs() != inputs
                or insight_commands.dependencies(choice, options, inputs) != saved
            ):
                raise ValueError("Источник изменился во время проверки.")
            if stop.is_set():
                raise InterruptedError("Проверка отменена.")
            publish_first(pending, final)

        with project_lock(choice.project):
            files = Files(choice.project)
            files.index()
            files.put(prefix + identity, data, stop=stop, publish=commit)
        if choice.insight:
            return ipc.InsightReady(
                type="event",
                event="insightReady",
                runId=run_id,
                stage=stage,
                insightId=identity,
            )
        return ipc.RecheckReady(
            type="event",
            event="recheckReady",
            runId=run_id,
            stage="recheck",
            recheckId=identity,
        )
    except Exception as exc:
        if stop.is_set():
            return ipc.Stopped(type="event", event="stopped", runId=run_id, stage=stage)
        logger.exception("Ошибка анализа %s %s", stage, run_id)
        return ipc.Failed(
            type="event",
            event="failed",
            runId=run_id,
            stage=stage,
            error=ipc.Error(
                code=f"{stage}Failed",
                stage=stage,
                message=str(exc) or type(exc).__name__,
            ),
        )
