"""Поиск лиц и чтение сохранённого каталога независимо от расшифровки."""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from backend import models
from backend.cast import store
from backend.contracts import ipc
from backend.project import ProjectFile

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Selection:
    project: ProjectFile
    key: str

    def check(self) -> None:
        if self.key != store.film_key(self.project):
            raise ValueError("MKV изменился")


def selection(project: ProjectFile, fields: dict[str, object]) -> Selection:
    if fields:
        raise ValueError("Лишние параметры распознавания лиц")
    return Selection(project, store.film_key(project))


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
        from backend.cast.detect import detect

        # @requirement REQ-CAST-001
        paths = models.verified_face_paths(stop)
        faces = detect(choice.project, paths, stop, progress)
        store.save(choice.project, choice.key, faces, stop, publish)
        return ipc.CastReady(
            type="event", event="castReady", stage="cast", runId=run_id
        )
    except Exception as exc:
        if stop.is_set():
            return ipc.Stopped(
                type="event", event="stopped", stage="cast", runId=run_id
            )
        logger.exception("Ошибка поиска лиц %s", run_id)
        return ipc.Failed(
            type="event",
            event="failed",
            stage="cast",
            runId=run_id,
            error=ipc.Error(
                code="castFailed", stage="cast", message=str(exc) or type(exc).__name__
            ),
        )
