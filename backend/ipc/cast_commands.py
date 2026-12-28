"""Поиск лиц, сопоставление групп и определение имён в сохранённом каталоге."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import cast

from backend import models
from backend.cast import store
from backend.contracts import generation, ipc
from backend.generation.transcription import read_transcript_by_id
from backend.inference.local_api import Target, targets
from backend.project import ProjectFile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Selection:
    project: ProjectFile
    key: str
    version: str | None = None
    transcript_id: str | None = None
    target: Target | None = None
    face_model: str = "sface"
    profiles: bool = False
    voice_model: str | None = None

    def speech(self) -> generation.Transcript:
        assert self.transcript_id is not None
        value = read_transcript_by_id(self.project, self.transcript_id)
        if not value or not value.get("segments"):
            raise ValueError("Нужна актуальная непустая расшифровка")
        return cast(generation.Transcript, value)

    def check(self) -> None:
        if self.key != store.film_key(self.project):
            raise ValueError("MKV изменился")
        if self.transcript_id is not None:
            self.speech()
        if self.version is not None and store.cast_id(self.project) != self.version:
            raise ValueError("Каталог устарел, обновите персонажей")


def selection(project: ProjectFile, fields: dict[str, object]) -> Selection:
    key = store.film_key(project)
    if not fields:
        return Selection(project, key)
    version = fields.get("castId")
    if not isinstance(version, str) or not version:
        raise ValueError("Укажите версию каталога")
    base = {"operation", "castId"}
    if fields.get("operation") == "regroup":
        if fields.keys() == base:
            return Selection(project, key, version)
        model = fields.get("faceModel")
        if (
            fields.keys() == base | {"faceModel"}
            and isinstance(model, str)
            and model in ("mobilefacenet", "ensemble")
        ):
            return Selection(project, key, version, face_model=model)
    if fields.get("operation") == "names":
        required = base | {"transcriptId", "target"}
        model = fields.get("voiceModel")
        if model in ("profiles", "tracks", "community"):
            required.add("voiceModel")
        if fields.keys() != required:
            raise ValueError("Неверные параметры распознавания персонажей")
        transcript = fields["transcriptId"]
        if (
            not isinstance(transcript, str)
            or not transcript.strip()
            or "\0" in transcript
        ):
            raise ValueError("Укажите идентификатор расшифровки")
        target = targets({"events": fields["target"]}, {"events"})["events"]
        return Selection(
            project,
            key,
            version,
            transcript,
            target,
            profiles=model == "profiles",
            voice_model=model
            if isinstance(model, str) and model != "profiles"
            else None,
        )
    raise ValueError("Неверные параметры распознавания персонажей")


def source_key(project: ProjectFile) -> str | None:
    film = project.draft.film
    return store.film_key(project) if film is not None and film.is_file() else None


# @requirement REQ-CAST-003
def read(
    project: ProjectFile, method: str, fields: dict[str, object]
) -> dict[str, object]:
    if method == "castFaces":
        return store.page(project, fields)
    if fields:
        raise ValueError("Лишние параметры каталога")
    return {"cast": store.catalog(project)}


# @requirement REQ-CAST-004
# @requirement REQ-CAST-005
def edit(project: ProjectFile, fields: dict[str, object]) -> dict[str, object]:
    return store.edit(project, fields)


# @requirement REQ-CAST-010
def _dialogues(
    choice: Selection,
    speech: generation.Transcript,
    stop: Event,
    progress: Callable[[int, int], None],
) -> tuple[store.Face, list[store.Face]]:
    from backend.generation import voice_map

    assert choice.voice_model
    version, annotations = store.annotations(choice.project)
    if version != choice.version:
        raise ValueError("Каталог устарел, обновите персонажей")
    for faces in annotations.values():
        for face in faces:
            face["name"] = ""
    rows = voice_map.analyze(
        choice.project,
        speech,
        annotations,
        choice.voice_model,
        stop,
        progress,
        **({"target": choice.target} if choice.voice_model == "community" else {}),
    )
    if stop.is_set():
        raise InterruptedError
    current = store._current(choice.project, version)
    for segment, row in zip(speech["segments"], rows, strict=True):
        if row["segmentId"] != segment["segmentId"]:
            raise ValueError("Карта голосов не соответствует расшифровке")
        if row["faceId"] and current.group(row["faceId"]).excluded:
            raise ValueError("Персонаж исключён")
    # @requirement REQ-CAST-011
    current.clear_dialogues()
    supported = voice_map.support(rows, current.suggestions, annotations)
    return {
        "voiceModel": choice.voice_model,
        "transcriptId": choice.transcript_id,
        "speakers": [{k: v for k, v in row.items() if k != "name"} for row in rows],
    }, supported


# @requirement REQ-CAST-002
def run(
    choice: Selection,
    run_id: str,
    stop: Event,
    emit: Callable[[ipc.Progress], None],
    publish: Callable[[Path, Path], None],
) -> ipc.CastReady | ipc.Stopped | ipc.Failed:
    last = -1

    def progress(current: int, total: int) -> None:
        nonlocal last
        bucket = current * 299 // max(total, 1)
        if bucket <= last:
            return
        last = bucket
        emit(
            ipc.Progress(
                type="event",
                event="progress",
                stage="cast",
                runId=run_id,
                current=current,
                total=total,
            )
        )

    try:
        if stop.is_set():
            raise InterruptedError
        project = choice.project
        if choice.version is None:
            from backend.cast.detect import detect

            # @requirement REQ-CAST-001
            paths = models.verified_face_paths(stop)
            faces = detect(project, paths, stop, progress)
            store.save(project, choice.key, faces, stop, publish)
        else:

            def commit(pending: Path, final: Path) -> None:
                if stop.is_set():
                    raise InterruptedError
                publish(pending, final)

            if choice.target is not None:
                from backend.cast.names import identify

                # @requirement REQ-CAST-007
                if store.cast_id(project) != choice.version:
                    raise ValueError("Каталог устарел, обновите персонажей")
                speech = choice.speech()
                dialogues = None
                supported = None
                if choice.voice_model:
                    dialogues, supported = _dialogues(
                        choice,
                        speech,
                        stop,
                        lambda n, total: progress(500 * n // max(total, 1), 1000),
                    )

                def second_half(n: int, total: int) -> None:
                    progress(500 + 500 * n // max(total, 1), 1000)

                names = identify(
                    project,
                    speech,
                    choice.target,
                    stop,
                    second_half if dialogues else progress,
                    choice.profiles,
                    dialogues["speakers"] if dialogues else None,
                )
                choice.speech()
                store.automate(
                    project,
                    choice.version,
                    commit,
                    names=names,
                    profiles=choice.profiles,
                    dialogues=dialogues,
                    suggestions=supported,
                )
            else:
                from backend.cast.regroup import regroup

                current = store._current(project, choice.version)
                if not current.can_regroup:
                    raise ValueError(
                        "Повторное сопоставление недоступно для этого каталога"
                    )
                groups = {gid: g.ordered() for gid, g in current.groups.items()}
                suggestions = None
                if choice.face_model == "ensemble":
                    from backend.cast.ensemble import compare

                    merges, suggestions = compare(
                        groups,
                        models.verified_face_paths(stop),
                        models.verified_comparison_path("mobilefacenet", stop),
                        stop,
                        progress,
                    )
                else:
                    weights = (
                        models.verified_comparison_path("mobilefacenet", stop)
                        if choice.face_model == "mobilefacenet"
                        else models.verified_face_paths(stop)
                    )
                    merges = regroup(project, groups, weights, stop, progress)
                store.automate(
                    project,
                    choice.version,
                    commit,
                    merges=merges,
                    suggestions=suggestions,
                )
            if stop.is_set():
                raise InterruptedError
        return ipc.CastReady(
            type="event", event="castReady", stage="cast", runId=run_id
        )
    except Exception as exc:
        if stop.is_set():
            return ipc.Stopped(
                type="event", event="stopped", stage="cast", runId=run_id
            )
        logger.exception("Ошибка распознавания персонажей %s", run_id)
        return ipc.Failed(
            type="event",
            event="failed",
            stage="cast",
            runId=run_id,
            error=ipc.Error(
                code="castFailed", stage="cast", message=str(exc) or type(exc).__name__
            ),
        )
