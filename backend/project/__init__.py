"""Локальный проект. Полный проход по PTS выполняет только admit_video."""

import json
import math
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import UUID, uuid4

from backend.contracts import AnalysisSettings, ModelVersion, Project
from backend.project.video import (
    AdmittedVideo,
    AudioTrack,
    Film,
    admit_video,
    audio_tracks,
    inspect_film,
)

__all__ = [
    "AdmittedVideo",
    "AudioProbe",
    "AudioTrack",
    "Draft",
    "Film",
    "ProjectFile",
    "admit_video",
    "audio_tracks",
    "create_project",
    "inspect_film",
    "open_project",
    "validate_settings",
]


@dataclass(frozen=True)
class Draft:
    name: str
    radius_seconds: float
    film: Path | None = None
    csv: Path | None = None
    voice_dir: Path | None = None
    analysis: AnalysisSettings | None = None
    # @requirement REQ-PRJ-004
    mode: str = "narration"
    reading_speed: float = 15
    line_limit: int = 42
    audio_stream: int | None = None
    allow_silent: bool = False
    _audio_source: str | None = field(default=None, compare=False, repr=False)
    adaptive_search: bool = False

    @property
    def active_voice_dir(self) -> Path | None:
        return self.voice_dir if self.mode == "narration" else None

    # @requirement REQ-PRJ-006
    # @requirement REQ-MDL-005
    def require_analysis(self) -> AnalysisSettings:
        """Настройки поиска и модели без повторной проверки материалов."""
        if self.analysis is None:
            raise ValueError("Укажите настройки анализа")
        validate_settings(self.analysis, for_search=True)
        return self.analysis

    def require_project(self) -> Project:
        if self.mode != "narration":
            raise ValueError("Для проекта с диктором выберите режим «С диктором»")
        _validate_materials(self)
        if (
            self.film is None
            or self.csv is None
            or self.voice_dir is None
            or self.analysis is None
        ):
            raise ValueError("Выберите MKV, CSV, папку озвучки и настройки модели")
        validate_settings(self.analysis)
        if missing := _unavailable(self):
            raise ValueError("Недоступны материалы: " + ", ".join(map(str, missing)))
        return Project(
            self.film, self.csv, self.voice_dir, self.radius_seconds, self.analysis
        )

    # @requirement REQ-PRJ-001
    # @requirement REQ-PRJ-006
    def require_subtitles(self) -> AudioTrack | None:
        """Проверить материалы и вернуть выбранную дорожку или согласованную тишину."""
        if self.mode != "subtitles":
            raise ValueError("Выберите режим «С субтитрами»")
        _validate_materials(self)
        _validate_subtitles(self)
        if self.film is None or self.csv is None:
            raise ValueError("Выберите MKV и CSV")
        if missing := _unavailable(self):
            raise ValueError("Недоступны материалы: " + ", ".join(map(str, missing)))
        tracks = audio_tracks(self.film)
        if self._audio_source is not None and self._audio_source != _signature(
            self.film
        ):
            raise ValueError("Фильм изменился, проверьте выбор звука заново")
        # @requirement REQ-AUD-005
        if not tracks:
            if not self.allow_silent:
                raise ValueError(
                    "В MKV нет звуковых дорожек. Подтвердите сборку без звука"
                )
            return None
        if self.allow_silent:
            raise ValueError("В MKV есть звук, выберите дорожку")
        # @requirement REQ-AUD-004
        if self.audio_stream is None:
            return next((track for track in tracks if track.is_default), tracks[0])
        for track in tracks:
            if track.index == self.audio_stream:
                return track
        raise ValueError(f"В MKV нет звуковой дорожки {self.audio_stream}")


def _signature(film: Path) -> str:
    stat = film.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}:{film}"


@dataclass(frozen=True)
class AudioProbe:
    film: Path
    source: str
    tracks: tuple[AudioTrack, ...]

    @classmethod
    def read(cls, film: Path, *, stop: Event | None = None) -> "AudioProbe":
        if not film.is_absolute() or film.suffix.lower() != ".mkv":
            raise ValueError("Укажите полный путь к MKV")
        before = _signature(film)
        tracks = audio_tracks(film) if stop is None else audio_tracks(film, stop=stop)
        if before != _signature(film):
            raise ValueError("Фильм изменился, проверьте выбор звука заново")
        return cls(film, before, tracks)

    def check(self, draft: Draft) -> None:
        if self.film != draft.film or self.source != _signature(self.film):
            raise ValueError("Фильм изменился, проверьте выбор звука заново")
        if draft.allow_silent and self.tracks:
            raise ValueError("В MKV есть звук, выберите дорожку")
        if draft.audio_stream is not None and not any(
            track.index == draft.audio_stream for track in self.tracks
        ):
            raise ValueError(f"В MKV нет звуковой дорожки {draft.audio_stream}")


# @requirement REQ-PRJ-005
def _restore_audio(draft: Draft) -> Draft:
    """Замена по тому же пути: быстрый признак без чтения содержимого MKV."""
    if draft.film is None or (draft.audio_stream is None and not draft.allow_silent):
        return replace(draft, _audio_source=None)
    if draft._audio_source is None:
        return replace(draft, audio_stream=None, allow_silent=False)
    try:
        source = _signature(draft.film)
    except OSError:
        # Временно отключённый диск не отменяет сохранённый выбор.
        return draft
    if draft._audio_source != source:
        return replace(draft, audio_stream=None, allow_silent=False, _audio_source=None)
    return draft


def _number(name: str, value: float) -> None:
    if type(value) not in (int, float) or (
        type(value) is float and not math.isfinite(value)
    ):
        raise ValueError(f"{name}={value!r}: нужно конечное число")


# @requirement REQ-MDL-005
def validate_settings(settings: AnalysisSettings, *, for_search: bool = False) -> None:
    if not isinstance(settings.model, ModelVersion):
        raise TypeError(f"model={settings.model!r}: нужна версия модели")
    for name, value in (
        ("bundle_id", settings.model.bundle_id),
        ("revision", settings.model.revision),
        ("sampling", settings.sampling),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}={value!r}: нужна непустая строка")
    if for_search and settings.sampling not in ("fixed", "dense"):
        raise ValueError(f"Не поддерживается sampling={settings.sampling!r}")
    for name in (
        "image_long_side_px",
        "images_per_shot",
        "max_images_per_request",
        "context_tokens",
        "reply_tokens",
    ):
        size = getattr(settings, name)
        if type(size) is not int or size <= 0:
            raise ValueError(f"{name}={size!r}: нужно положительное целое")
    if settings.reply_tokens >= settings.context_tokens:
        raise ValueError(
            f"reply_tokens={settings.reply_tokens}: нет места для входа "
            f"при context_tokens={settings.context_tokens}"
        )
    if type(settings.seed) is not int:
        raise ValueError(f"seed={settings.seed!r}: нужно целое")
    _number("temperature", settings.temperature)
    _number("top_p", settings.top_p)
    if settings.temperature < 0:
        raise ValueError(f"temperature={settings.temperature}: нужна температура ≥ 0")
    if not 0 <= settings.top_p <= 1:
        raise ValueError(f"top_p={settings.top_p}: нужна вероятность от 0 до 1")


def _validate(project: Draft) -> None:
    # В файле проекта оба набора должны быть корректными, даже если для
    # проверки готовности сейчас нужен только один.
    _validate_materials(project)
    _validate_subtitles(project)
    if project.analysis is not None:
        validate_settings(project.analysis)


# @requirement REQ-SEL-004
def _validate_materials(project: Draft) -> None:
    if not isinstance(project.name, str) or not project.name.strip():
        raise ValueError("Укажите название проекта")
    _number("radius_seconds", project.radius_seconds)
    if project.radius_seconds <= 0:
        raise ValueError(f"radius_seconds={project.radius_seconds}: нужен радиус > 0")
    if type(project.adaptive_search) is not bool:
        raise TypeError("adaptive_search: нужно логическое значение")
    if project.adaptive_search and project.radius_seconds != 15:
        raise ValueError("Для адаптивного поиска нужен начальный радиус 15 секунд")
    if project.mode not in ("narration", "subtitles"):
        raise ValueError("Неизвестный режим проекта")
    for path, suffix in ((project.film, ".mkv"), (project.csv, ".csv")):
        if path is not None and path.suffix.lower() != suffix:
            raise ValueError(f"{path}: нужен файл {suffix}")
    for path in (project.film, project.csv, project.voice_dir):
        if path is not None and (not path.is_absolute() or "\0" in str(path)):
            raise ValueError(f"Нужен абсолютный путь: {path}")


def _validate_subtitles(project: Draft) -> None:
    # @requirement REQ-SUB-001
    _number("reading_speed", project.reading_speed)
    if project.reading_speed <= 0:
        raise ValueError("reading_speed: нужна положительная скорость чтения")
    # @requirement REQ-SUB-007
    if type(project.line_limit) is not int or project.line_limit <= 0:
        raise ValueError("line_limit: нужно положительное целое")
    if project._audio_source is not None and not isinstance(project._audio_source, str):
        raise TypeError("Неверный признак источника звука")
    if project.audio_stream is not None and (
        type(project.audio_stream) is not int or project.audio_stream < 0
    ):
        raise ValueError("audio_stream: нужен неотрицательный целый индекс дорожки")
    if type(project.allow_silent) is not bool:
        raise ValueError("allow_silent: нужно логическое значение")
    if project.allow_silent and project.audio_stream is not None:
        raise ValueError("Нельзя одновременно выбрать дорожку и сборку без звука")
    if project.film is None and (
        project.allow_silent or project.audio_stream is not None
    ):
        raise ValueError("Сначала выберите MKV")


# @requirement REQ-PRJ-002
def _unavailable(project: Draft) -> tuple[Path, ...]:
    missing = []
    for path in (project.film, project.csv):
        if path is None:
            continue
        try:
            if not path.is_file():
                missing.append(path)
                continue
            with path.open("rb"):
                pass
        except OSError:
            missing.append(path)
    if (voice := project.active_voice_dir) is not None:
        try:
            with os.scandir(voice):
                pass
        except OSError:
            missing.append(voice)
    return tuple(missing)


@dataclass(frozen=True)
class ProjectFile:
    path: Path
    draft: Draft
    unavailable: tuple[Path, ...]
    project_id: UUID
    _snapshot: bytes

    def audio_changed(self, probe: AudioProbe) -> bool:
        if self.draft.film != probe.film:
            return False
        # Открытие уже могло сбросить устаревший выбор в памяти. Сравниваем
        # с сохранённым снимком этой ревизии, не перечитывая файл проекта.
        saved = json.loads(self._snapshot)["project"]
        selected = (
            saved.get("allow_silent", False) or saved.get("audio_stream") is not None
        )
        return bool(selected and saved.get("_audio_source") != probe.source)

    def refresh(self) -> "ProjectFile":
        reopened = open_project(self.path.parent)
        if reopened._snapshot != self._snapshot:
            raise ValueError("Проект изменился, откройте его заново")
        return reopened

    def save(
        self,
        project: Draft,
        *,
        probe: AudioProbe | None = None,
        audio_reconfirmed: bool = False,
    ) -> "ProjectFile":
        # replace(draft, film=...) переносит старый выбор. Клиент может явно
        # выбрать тот же индекс у нового фильма в одной команде с заменой MKV.
        same_choice = (
            project.audio_stream == self.draft.audio_stream
            and project.allow_silent is self.draft.allow_silent
            and type(project.audio_stream) is type(self.draft.audio_stream)
        )
        same_film = project.film == self.draft.film
        if not same_film and same_choice and probe is None:
            project = replace(project, audio_stream=None, allow_silent=False)
        source = self.draft._audio_source if same_film and same_choice else None
        if audio_reconfirmed:
            if probe is None or (
                not project.allow_silent and project.audio_stream is None
            ):
                raise ValueError("Проверьте дорожки и подтвердите выбор звука")
            source = None
        elif project.mode == "narration" and same_film and same_choice:
            # Скрытый выбор восстанавливаем по сохранённой привязке, а не
            # по пробе из режима субтитров, сделанной до или после замены MKV.
            probe = None
        project = replace(project, _audio_source=source)
        return _write(self.path, project, self.project_id, self._snapshot, probe)


# @requirement REQ-PRJ-001
def create_project(directory: Path, project: Draft) -> ProjectFile:
    if project._audio_source is not None:
        project = replace(_restore_audio(project), _audio_source=None)
    return _write(directory.resolve() / "project.json", project, uuid4(), None)


# @requirement REQ-OUT-005
def _write(
    path: Path,
    project: Draft,
    project_id: UUID,
    previous: bytes | None,
    probe: AudioProbe | None = None,
) -> ProjectFile:
    _validate(project)
    if (
        probe is None
        and project._audio_source is None
        and (project.allow_silent or project.audio_stream is not None)
        and project.film is not None
        and project.film.is_file()
    ):
        probe = AudioProbe.read(project.film)
    retained = probe is not None and probe.source == project._audio_source
    if probe is not None:
        project = replace(project, _audio_source=probe.source)
    else:
        project = _restore_audio(project)
    for source in (project.film, project.csv, project.active_voice_dir):
        if source is None:
            continue
        if source.resolve() == path or (
            source.exists() and path.exists() and source.samefile(path)
        ):
            raise ValueError(f"Файл проекта совпадает с исходником: {source}")
    snapshot = json.dumps(
        {
            "version": 1,
            "project_id": project_id.hex,
            "revision": uuid4().hex,
            "project": asdict(project),
        },
        ensure_ascii=False,
        default=str,
        allow_nan=False,
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / path.name
        tmp.write_bytes(snapshot)
        if previous is not None and (
            path.is_symlink() or path.read_bytes() != previous
        ):
            raise ValueError(f"Проект изменился, откройте его заново: {path}")
        if probe is not None:
            try:
                probe.check(project)
            except OSError:
                # После пробы диск мог отключиться. Только прежний выбор
                # для того же снимка MKV допускает сохранение без доступа.
                if not retained:
                    raise
        if previous is None:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    return ProjectFile(path, project, _unavailable(project), project_id, snapshot)


def _identifier(name: str, value: object) -> UUID:
    if isinstance(value, str):
        try:
            identifier = UUID(value)
        except ValueError:
            pass
        else:
            if identifier.version == 4 and identifier.hex == value:
                return identifier
    raise ValueError(f"{name}: ожидался UUID4 в формате hex")


# @requirement REQ-RUN-004
# @requirement REQ-MDL-004
def open_project(directory: Path) -> ProjectFile:
    path = directory.resolve() / "project.json"
    if path.is_symlink():
        raise ValueError(f"Ожидался файл проекта, не ссылка: {path}")
    snapshot = path.read_bytes()
    try:
        data = json.loads(snapshot)
        if data["version"] != 1:
            raise ValueError("Неизвестная версия проекта")
        revision = _identifier("revision", data["revision"])
        # У старых проектов первая сохранённая после открытия версия закрепит ID.
        project_id = (
            _identifier("project_id", data["project_id"])
            if "project_id" in data
            else revision
        )
        fields = data["project"]
        settings = fields["analysis"]
        if settings is not None:
            model = ModelVersion(**settings.pop("model"))
            fields["analysis"] = AnalysisSettings(model=model, **settings)
        for key in ("film", "csv", "voice_dir"):
            if fields[key] is not None:
                fields[key] = Path(fields[key])
        project = Draft(**fields)
    except (AttributeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Неверное описание проекта: {path}") from exc
    _validate(project)
    project = _restore_audio(project)
    return ProjectFile(path, project, _unavailable(project), project_id, snapshot)
