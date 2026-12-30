"""Разбор сохранённой хронологии и версионные правки сцен."""

import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
from threading import Event
from time import monotonic_ns
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict, cast
from uuid import uuid4

from backend.cache.files import Files, publish_new
from backend.cast import store
from backend.contracts import generation, ipc
from backend.generation.transcription import read_transcript_by_id
from backend.inference.local_api import targets
from backend.ipc import audit_commands, dialogue_commands, local_commands
from backend.project import ProjectFile

if TYPE_CHECKING:
    from backend.generation.scenes import Scene

logger = logging.getLogger(__name__)
STAGES = {"blocks", "scenes"}


class Analysis(TypedDict):
    analysisId: str
    dialogueId: str
    scenes: list["Scene"]
    elapsedMs: int
    edited: bool
    editFields: NotRequired[dict[str, list[str]]]


def _records(files: Files, kind: str) -> Iterator[tuple[str, dict[str, Any]]]:
    for key in sorted(files.keys(kind)):
        data = files.get(key)
        if data is not None:
            yield key, json.loads(data)


def _by_parent(files: Files, kind: str, parent: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for key, record in _records(files, kind):
        grouped.setdefault(record[parent], {})[key] = record
    return grouped


# @requirement REQ-SCN-004
def versions(files: Files, source: dialogue_commands.Selection) -> dict[str, str]:
    result = {}
    identities = {source.dialogue_id}
    for key, audit in audit_commands.records(files):
        if key == audit_commands.variant(source, audit).key:
            result[key] = audit["report"]["auditId"]
            identities.update(audit["copies"])
    for key, record in _records(files, "scenes"):
        if record["dialogueId"] not in identities:
            continue
        models = targets(record.get("sceneModels", {}), STAGES)
        parent = replace(source, dialogue_id=record["dialogueId"])
        if key == Selection(parent, None, models).key:
            result[key] = record["analysisId"]
    return result


# @requirement REQ-AUDIT-004
def _sources(
    source: dialogue_commands.Selection,
    story: generation.Dialogue,
    speech: generation.Transcript,
    records: dict[str, audit_commands.Record],
) -> Iterator[tuple[dialogue_commands.Selection, dict[str, object]]]:
    audits = []
    copies: list[tuple[dialogue_commands.Selection, dict[str, object]]] = []
    for key, record in records.items():
        models = record["auditModels"]
        variant = audit_commands.variant(source, record)
        if key != variant.key:
            continue
        if variant.contradictions:
            try:
                audit_commands._verify(variant, record, story, speech)
            except (KeyError, TypeError, ValueError):
                logger.warning("Пропущена повреждённая проверка %s", key)
                continue
        kind = {"auditKind": "contradictions"} if variant.contradictions else {}
        audits.append(
            {**kind, "auditModels": models, "auditId": record["report"]["auditId"]}
        )
        for identity, snapshot in record["copies"].items():
            copies.append(
                (
                    replace(source, dialogue_id=identity),
                    {
                        "originalId": source.dialogue_id,
                        "auditModels": models,
                        **kind,
                        "eventCount": snapshot["eventCount"],
                    },
                )
            )
    yield (
        source,
        {"eventCount": len(story["events"]), **({"audits": audits} if audits else {})},
    )
    yield from copies


# @requirement REQ-SCN-001
# @requirement REQ-LLM-003
def sources(project: ProjectFile) -> list[dict[str, object]]:
    from backend.ipc import narrative_commands

    files = Files(project)
    files.index()
    analyses = _by_parent(files, "scenes", "dialogueId")
    narratives = _by_parent(files, "narrative", "analysisId")
    checks = _by_parent(files, "continuity", "narrativeId")
    audits: dict[str, dict[str, audit_commands.Record]] = {}
    for key, record in audit_commands.records(files):
        audits.setdefault(record["report"]["dialogueId"], {})[key] = record
    result: list[dict[str, object]] = []
    for key, story in _records(files, "dialogue"):
        choice = dialogue_commands.Selection(
            project,
            story["transcriptId"],
            story["dialogueId"],
            story.get("mode", "dialogue"),
            targets(story.get("models", {}), dialogue_commands.STAGES),
        )
        if (
            key != choice.key
            or not story["events"]
            or not (original := dialogue_commands.original(choice))
        ):
            continue
        speech = read_transcript_by_id(project, choice.transcript_id)
        if speech is None:
            continue
        for parent, metadata in _sources(
            choice,
            original,
            cast(generation.Transcript, speech),
            audits.get(story["dialogueId"], {}),
        ):
            variants = []
            assert parent.dialogue_id
            for scene_key, analysis in analyses.get(parent.dialogue_id, {}).items():
                models = targets(analysis.get("sceneModels", {}), STAGES)
                version = analysis["analysisId"]
                selected = Selection(parent, version, models)
                if scene_key != selected.key:
                    continue
                variants.append(
                    {
                        "sceneModels": models,
                        "analysisId": version,
                        "edited": analysis["edited"],
                        "elapsedMs": analysis["elapsedMs"],
                        "sceneCount": len(analysis["scenes"]),
                        "blockCount": sum(
                            len(scene["blocks"]) for scene in analysis["scenes"]
                        ),
                        "narratives": narrative_commands.summaries(
                            selected, narratives.get(version, {}), checks
                        ),
                    }
                )
            result.append(
                {
                    **local_commands.options(choice.models),
                    **({"variants": variants} if variants else {}),
                    "transcriptId": choice.transcript_id,
                    "dialogueId": parent.dialogue_id,
                    "mode": choice.mode,
                    "streamIndex": speech["streamIndex"],
                    "title": speech["title"],
                    "bundleId": speech["bundleId"],
                    "revision": speech["revision"],
                    **metadata,
                }
            )
    return result


@dataclass(frozen=True)
class Selection:
    source: dialogue_commands.Selection
    analysis_id: str | None
    models: local_commands.Models = field(default_factory=dict)

    @property
    def key(self) -> str:
        identity = json.dumps([self.source.key, self.source.dialogue_id]).encode()
        return local_commands.variant_key("scenes", identity, self.models)

    # @requirement REQ-SCN-004
    def check(
        self, *, with_edits: bool = False
    ) -> tuple[generation.Dialogue, Analysis | None]:
        story = dialogue_commands.read(self.source)
        if not story or not story["events"]:
            raise ValueError("Хронология недоступна. Обновите список источников.")
        previous = _stored(self, with_edits=with_edits)
        if self.analysis_id != (previous["analysisId"] if previous else None):
            raise ValueError("Версия разбора изменилась. Откройте сцены заново.")
        return story, previous

    # @requirement REQ-SCN-004
    # @requirement REQ-GEN-015
    def publish(self, pending: Path, final: Path) -> None:
        self.check()
        if self.analysis_id is not None:
            pending.replace(final)
        else:
            publish_new(pending, final)


def selection(
    project: ProjectFile, fields: dict[str, object], method: str
) -> Selection:
    version = None
    if method != "scenes":
        if "analysisId" not in fields:
            raise ValueError("Укажите версию разбора")
        value = fields.pop("analysisId")
        if isinstance(value, str) and value.strip():
            version = value
        elif value is not None or method != "generateScenes":
            raise ValueError("Неверная версия разбора")
    if "dialogueId" not in fields or "mode" not in fields:
        raise ValueError("Укажите хронологию и способ анализа")
    models = targets(fields.pop("sceneModels", {}), STAGES)
    return Selection(
        dialogue_commands.selection(project, fields, True), version, models
    )


def _stored(choice: Selection, *, with_edits: bool = False) -> Analysis | None:
    files = Files(choice.source.project)
    files.index()
    data = files.get(choice.key)
    if data is None:
        return None
    record = json.loads(data)
    if not with_edits:
        record.pop("editFields", None)
    if record.pop("sceneModels", {}) != choice.models:
        raise ValueError("Разбор не соответствует настройкам")
    analysis: Analysis = record
    if analysis["dialogueId"] != choice.source.dialogue_id:
        raise ValueError("Разбор не соответствует хронологии")
    return analysis


def read(choice: Selection) -> Analysis | None:
    story = dialogue_commands.read(choice.source)
    return _stored(choice) if story and story["events"] else None


# @requirement REQ-SCN-004
# @requirement REQ-PLT-006
def _edit_fields(
    previous: Analysis, scenes: list["Scene"], story: generation.Dialogue
) -> dict[str, list[str]]:
    """Метки привязаны к началу сцены/блока, а не к меняющимся номерам."""
    marked = previous.get("editFields", {})
    fields: dict[str, list[str]] = {}
    if "legacy" in marked or (previous["edited"] and "editFields" not in previous):
        fields["legacy"] = []
    events = {e["eventId"]: e["text"] for e in story["events"]}
    old_blocks = {
        tuple(b["eventIds"]): b["text"] for s in previous["scenes"] for b in s["blocks"]
    }
    old_scenes = {s["blocks"][0]["eventIds"][0]: s for s in previous["scenes"]}
    old_titles = {
        k: s["title"]
        for s in previous["scenes"]
        for b in s["blocks"]
        for k in b["eventIds"]
    }
    for scene in scenes:
        first = scene["blocks"][0]["eventIds"][0]
        for block in scene["blocks"]:
            ids = tuple(block["eventIds"])
            # Разделение внутри блока заменяет общий текст исходными событиями.
            if ids in old_blocks:
                changed = (
                    ids[0] in marked.get("blockText", [])
                    or block["text"] != old_blocks[ids]
                )
            else:
                changed = block["text"] != " ".join(events[k] for k in ids)
            if changed:
                fields.setdefault("blockText", []).append(ids[0])
        starts = [k for b in scene["blocks"] for k in b["eventIds"] if k in old_scenes]
        if first not in old_scenes:
            # До сохранения продолжение могли склеить со следующей сценой.
            # UI составляет его описание только из правой части разделения.
            continuation = []
            for block in scene["blocks"]:
                if block["eventIds"][0] in old_scenes:
                    break
                continuation.append(block)
            old_scenes[first] = {
                **scene,
                "title": old_titles[first] + " · продолжение",
                "summary": " ".join(b["text"] for b in continuation),
                "blocks": continuation,
            }
            starts.insert(0, first)
        for key in ("title", "summary"):
            # При объединении UI соединяет прежние тексты, при разбиении
            # прежняя карточка остаётся только у первой части.
            separator = " / " if key == "title" else "\n"
            old = separator.join(old_scenes[k][key] for k in starts)
            part_key = f"{key}:{first}"
            if len(starts) == 1 and part_key not in marked:
                if scene[key] != old or first in marked.get(key, []):
                    fields.setdefault(key, []).append(first)
                continue
            # Правка и склейка могут попасть в одно сохранение. У совпавших
            # частей оставляем прежний статус, даже если соседний фрагмент
            # изменился или занял несколько строк.
            prior: list[bool] = []
            for k in starts:
                saved = marked.get(f"{key}:{k}", [])
                known = {part for text in saved for part in text.split(separator)}
                prior.extend(
                    k in marked.get(key, []) or part in known
                    for part in old_scenes[k][key].split(separator)
                )
            current = scene[key].split(separator)
            keep = [True] * len(current)
            for a, b, n in SequenceMatcher(
                None, old.split(separator), current, autojunk=False
            ).get_matching_blocks():
                keep[b : b + n] = prior[a : a + n]
            if all(keep):
                fields.setdefault(key, []).append(first)
            elif any(keep):
                fields[part_key] = [
                    part for part, changed in zip(current, keep, strict=True) if changed
                ]
    return fields


# @requirement REQ-GEN-015
def _store(
    choice: Selection,
    story: generation.Dialogue,
    scenes: object,
    elapsed: int,
    edited: bool,
    publish: Callable[[Path, Path], None],
    stop: Event | None = None,
    previous: Analysis | None = None,
) -> Analysis:
    from backend.generation import role_context
    from backend.generation.scenes import validate_scenes

    analysis = Analysis(
        analysisId=uuid4().hex,
        dialogueId=story["dialogueId"],
        scenes=validate_scenes(scenes, story),
        elapsedMs=elapsed,
        edited=edited,
    )
    record = dict(analysis)
    if previous and role_context.enabled(story):
        record["editFields"] = _edit_fields(previous, analysis["scenes"], story)
    if choice.models:
        record["sceneModels"] = choice.models
    data = json.dumps(record, ensure_ascii=False).encode()
    # Один замок с правками персонажей для обоих путей записи сцен.
    # Ждём его до входа в критическую секцию IPC, чтобы оставалась доступна остановка.
    with store._edit_lock(choice.source.project):
        files = Files(choice.source.project)
        files.index()
        files.put(
            choice.key,
            data,
            stop=stop,
            publish=publish,
            fresh_slot=choice.analysis_id is None,
        )
    return analysis


def save(choice: Selection, scenes: object) -> Analysis:
    story, previous = choice.check(with_edits=True)
    if previous is None:
        raise ValueError("Нет разбора для редактирования")

    return _store(
        choice,
        story,
        scenes,
        previous["elapsedMs"],
        True,
        choice.publish,
        previous=previous,
    )


def run(
    choice: Selection,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    publish: Callable[[Path, Path], None],
) -> ipc.ScenesReady | ipc.Stopped | ipc.Failed:
    def progress(current: int, total: int) -> None:
        emit(
            ipc.Progress(
                type="event",
                event="progress",
                runId=run_id,
                stage="scenes",
                current=current,
                total=total,
            )
        )

    try:
        from backend.generation.scenes import generate_scenes

        story, _ = choice.check()
        speech = read_transcript_by_id(
            choice.source.project, choice.source.transcript_id
        )
        if speech is None:
            raise ValueError("Расшифровка устарела или удалена")
        started = monotonic_ns()
        scenes = generate_scenes(
            story,
            cast(generation.Transcript, speech),
            stop,
            progress,
            **local_commands.options(choice.models),
        )
        elapsed = (monotonic_ns() - started) // 1_000_000
        analysis = _store(choice, story, scenes, elapsed, False, publish, stop)
        return ipc.ScenesReady(
            type="event",
            event="scenesReady",
            runId=run_id,
            stage="scenes",
            analysisId=analysis["analysisId"],
        )
    except Exception as exc:
        if stop.is_set():
            return ipc.Stopped(
                type="event", event="stopped", runId=run_id, stage="scenes"
            )
        logger.exception("Ошибка разбора сцен %s", run_id)
        return ipc.Failed(
            type="event",
            event="failed",
            runId=run_id,
            stage="scenes",
            error=ipc.Error(
                code="scenesFailed",
                stage="scenes",
                message=str(exc) or type(exc).__name__,
            ),
        )
