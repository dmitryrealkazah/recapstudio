"""Один открытый проект на соединение; ревизия действует только до смены снимка."""

from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend import recent
from backend.cache import cache_size, clear_cache
from backend.contracts import AnalysisSettings, ModelVersion
from backend.ipc.subtitle_preview import subtitle_preview
from backend.models.profiles import default_settings, runtime
from backend.project import (
    AudioProbe,
    Draft,
    ProjectFile,
    create_project,
    open_project,
)

METHODS = {
    "recent",
    "create",
    "open",
    "materials",
    "refresh",
    "cache",
    "clearCache",
    "audioTracks",
    "subtitlePreview",
}
_OPTIONS = {
    "mode": "mode",
    "readingSpeed": "reading_speed",
    "lineLimit": "line_limit",
    "audioStream": "audio_stream",
    "allowSilent": "allow_silent",
}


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


# @requirement REQ-SEL-004
def _adaptive(params: dict[str, object], default: bool) -> bool:
    value = params.get("adaptiveSearch", default)
    if type(value) is not bool:
        raise TypeError("adaptiveSearch: нужно логическое значение")
    return value


def _source(value: object) -> Path | None:
    return Path(text) if (text := _text(value)) else None


# @requirement REQ-MDL-005
def _analysis(value: object) -> AnalysisSettings:
    if not isinstance(value, dict) or not isinstance(value.get("model"), dict):
        raise TypeError("analysis: нужны настройки и версия модели")
    data = value.copy()
    model = ModelVersion(**data.pop("model"))
    settings = AnalysisSettings(model=model, **data)
    runtime(settings)
    return settings


def _cache(project: ProjectFile, *, clear: bool = False) -> dict[str, object]:
    try:
        report = clear_cache(project) if clear else cache_size(project)
    except (OSError, ValueError, RuntimeError) as exc:
        return {"bytes": None, "errors": [str(exc)]}
    return {"bytes": report.size_bytes, "errors": report.errors}


class Session:
    current: ProjectFile | None = None
    revision = ""
    probe: AudioProbe | None = None

    def snapshot(self, params: dict[str, object]) -> ProjectFile:
        _fields(params, "inputRevision")
        current = self.current
        if (
            current is None
            or params["inputRevision"] != self.revision
            or current.path.is_symlink()
            or current.path.read_bytes() != current._snapshot
        ):
            raise ValueError("Проект изменился, откройте его заново")
        return current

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
        self.probe = None
        self.revision = uuid4().hex
        draft = project.draft
        return {
            "inputRevision": self.revision,
            "path": str(project.path.parent),
            "name": draft.name,
            "radiusSeconds": draft.radius_seconds,
            "adaptiveSearch": draft.adaptive_search,
            "film": str(draft.film or ""),
            "csv": str(draft.csv or ""),
            "voiceDir": str(draft.voice_dir or ""),
            # @requirement REQ-MDL-004
            "analysis": asdict(draft.analysis or default_settings()),
            **{key: getattr(draft, field) for key, field in _OPTIONS.items()},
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
            if method == "create" and "adaptiveSearch" in params:
                extra = (*extra, "adaptiveSearch")
            _fields(params, "path", *extra)
            path = Path(_text(params["path"]))
            if not path.is_absolute():
                raise ValueError("Укажите полный путь к папке проекта")
            if method == "open":
                project = open_project(path)
            else:
                draft = Draft(
                    _text(params["name"]),
                    _radius(params["radiusSeconds"]),
                    adaptive_search=_adaptive(params, False),
                )
                project = create_project(path, draft)
            return self._select(project, remember=True)

        current = self.current
        if not current or params.get("inputRevision") != self.revision:
            raise ValueError("Проект изменился, откройте его заново")
        # @requirement REQ-RUN-004
        if method == "audioTracks":
            _fields(params, "inputRevision", "film")
            film = _text(params["film"])
            self.probe = None
            self.probe = AudioProbe.read(Path(film))
            return {
                "inputRevision": self.revision,
                "film": film,
                **({"audioChanged": True} if current.audio_changed(self.probe) else {}),
                "tracks": [
                    {
                        "index": track.index,
                        "language": track.language,
                        "title": track.title,
                        "isDefault": track.is_default,
                    }
                    for track in self.probe.tracks
                ],
            }
        if method == "materials":
            options = _OPTIONS if "mode" in params else {}
            reconfirmed = params.get("audioReconfirmed", False)
            if type(reconfirmed) is not bool:
                raise TypeError("audioReconfirmed: нужно логическое значение")
            confirmation = (
                ("audioReconfirmed",)
                if options and "audioReconfirmed" in params
                else ()
            )
            _fields(
                params,
                "inputRevision",
                "film",
                "csv",
                "voiceDir",
                "radiusSeconds",
                *(("adaptiveSearch",) if "adaptiveSearch" in params else ()),
                *options,
                *confirmation,
                *(("analysis",) if options and "analysis" in params else ()),
            )
            # Как при чтении project.json, типы проверяет проект до записи.
            settings: dict[str, Any] = {
                field: params[key] for key, field in options.items()
            }
            if "analysis" in params:
                settings["analysis"] = _analysis(params["analysis"])
            voice = _source(params["voiceDir"])
            if (
                settings.get("mode", current.draft.mode) == "subtitles"
                and voice is not None
                and not voice.is_absolute()
            ):
                voice = current.draft.voice_dir
            updated = replace(
                current.draft,
                film=_source(params["film"]),
                csv=_source(params["csv"]),
                voice_dir=voice,
                radius_seconds=_radius(params["radiusSeconds"]),
                adaptive_search=_adaptive(params, current.draft.adaptive_search),
                **settings,
            )
            probe = None
            if options and (updated.allow_silent or updated.audio_stream is not None):
                if self.probe is not None and self.probe.film == updated.film:
                    probe = self.probe
                elif (
                    updated.film != current.draft.film
                    or updated.allow_silent != current.draft.allow_silent
                    or updated.audio_stream != current.draft.audio_stream
                ):
                    raise ValueError("Проверьте звуковые дорожки MKV заново")
            return self._select(
                current.save(updated, probe=probe, audio_reconfirmed=reconfirmed)
            )

        if method == "subtitlePreview":
            return subtitle_preview(self.snapshot(params).draft, self.revision)
        _fields(params, "inputRevision")
        if method == "refresh":
            return self._select(current.refresh())
        return _cache(current, clear=method == "clearCache")
