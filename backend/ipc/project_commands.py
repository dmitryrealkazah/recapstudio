"""Один открытый проект на соединение; ревизия действует только до смены снимка."""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from backend import recent
from backend.cache import cache_size, clear_cache
from backend.project import Draft, ProjectFile, create_project, open_project

METHODS = {"recent", "create", "open", "materials", "refresh", "cache", "clearCache"}


def _fields(params: dict[str, object], *keys: str) -> None:
    if params.keys() != set(keys):
        raise ValueError("Неверные поля команды проекта")


def _text(value: object) -> str:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError("Нужно текстовое значение без нулевых символов")
    return value.strip()


def _radius(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Укажите радиус в секундах")
    return float(value)


def _source(value: object) -> Path | None:
    return Path(text) if (text := _text(value)) else None


def _cache(project: ProjectFile, *, clear: bool = False) -> dict[str, object]:
    try:
        report = clear_cache(project) if clear else cache_size(project)
    except (OSError, ValueError, RuntimeError) as exc:
        return {"bytes": None, "errors": [str(exc)]}
    return {"bytes": report.size_bytes, "errors": report.errors}


class Session:
    current: ProjectFile | None = None
    revision = ""

    def _select(
        self, project: ProjectFile, *, remember: bool = False
    ) -> dict[str, object]:
        warning = ""
        if remember:
            try:
                recent.remember(project)
            except (OSError, ValueError, RuntimeError) as exc:
                warning = f"Не удалось обновить недавние проекты: {exc}"
        self.current = project
        self.revision = uuid4().hex
        draft = project.draft
        return {
            "inputRevision": self.revision,
            "path": str(project.path.parent),
            "name": draft.name,
            "radiusSeconds": draft.radius_seconds,
            "film": str(draft.film or ""),
            "csv": str(draft.csv or ""),
            "voiceDir": str(draft.voice_dir or ""),
            "unavailable": list(map(str, project.unavailable)),
            "cache": _cache(project),
            "warning": warning,
        }

    def execute(self, method: str, params: dict[str, object]) -> dict[str, object]:
        if method == "recent":
            _fields(params)
            return {"projects": recent.listing()}
        if method in ("open", "create"):
            extra = ("name", "radiusSeconds") if method == "create" else ()
            _fields(params, "path", *extra)
            path = Path(_text(params["path"]))
            if not path.is_absolute():
                raise ValueError("Укажите полный путь к папке проекта")
            if method == "open":
                project = open_project(path)
            else:
                draft = Draft(_text(params["name"]), _radius(params["radiusSeconds"]))
                project = create_project(path, draft)
            return self._select(project, remember=True)

        current = self.current
        if not current or params.get("inputRevision") != self.revision:
            raise ValueError("Проект изменился, откройте его заново")
        if method == "materials":
            _fields(params, "inputRevision", "film", "csv", "voiceDir", "radiusSeconds")
            updated = replace(
                current.draft,
                film=_source(params["film"]),
                csv=_source(params["csv"]),
                voice_dir=_source(params["voiceDir"]),
                radius_seconds=_radius(params["radiusSeconds"]),
            )
            return self._select(current.save(updated))

        _fields(params, "inputRevision")
        if method == "refresh":
            reopened = open_project(current.path.parent)
            if replace(reopened, unavailable=current.unavailable) != current:
                raise ValueError("Проект изменился, откройте его заново")
            return self._select(reopened)
        return _cache(current, clear=method == "clearCache")
