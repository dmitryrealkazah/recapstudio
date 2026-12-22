"""Локальный проект. Полный проход по PTS выполняет только admit_video."""

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from backend.contracts import AnalysisSettings, ModelVersion, Project
from backend.project.video import AdmittedVideo, Film, admit_video, inspect_film

__all__ = [
    "AdmittedVideo",
    "Draft",
    "Film",
    "ProjectFile",
    "admit_video",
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

    def require_project(self) -> Project:
        _validate(self)
        if (
            self.film is None
            or self.csv is None
            or self.voice_dir is None
            or self.analysis is None
        ):
            raise ValueError("Выберите MKV, CSV, папку озвучки и настройки модели")
        if missing := _unavailable(self):
            raise ValueError("Недоступны материалы: " + ", ".join(map(str, missing)))
        return Project(
            self.film, self.csv, self.voice_dir, self.radius_seconds, self.analysis
        )


def _number(name: str, value: float) -> None:
    if type(value) not in (int, float) or (
        type(value) is float and not math.isfinite(value)
    ):
        raise ValueError(f"{name}={value!r}: нужно конечное число")


# @requirement REQ-MDL-005
def validate_settings(settings: AnalysisSettings) -> None:
    if not isinstance(settings.model, ModelVersion):
        raise TypeError(f"model={settings.model!r}: нужна версия модели")
    for name, value in (
        ("bundle_id", settings.model.bundle_id),
        ("revision", settings.model.revision),
        ("sampling", settings.sampling),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name}={value!r}: нужна непустая строка")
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


# @requirement REQ-SEL-004
def _validate(project: Draft) -> None:
    if not isinstance(project.name, str) or not project.name.strip():
        raise ValueError("Укажите название проекта")
    _number("radius_seconds", project.radius_seconds)
    if project.radius_seconds <= 0:
        raise ValueError(f"radius_seconds={project.radius_seconds}: нужен радиус > 0")
    if project.analysis is not None:
        validate_settings(project.analysis)
    for path, suffix in ((project.film, ".mkv"), (project.csv, ".csv")):
        if path is not None and path.suffix.lower() != suffix:
            raise ValueError(f"{path}: нужен файл {suffix}")
    for path in (project.film, project.csv, project.voice_dir):
        if path is not None and (not path.is_absolute() or "\0" in str(path)):
            raise ValueError(f"Нужен абсолютный путь: {path}")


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
    if project.voice_dir is not None:
        try:
            with os.scandir(project.voice_dir):
                pass
        except OSError:
            missing.append(project.voice_dir)
    return tuple(missing)


@dataclass(frozen=True)
class ProjectFile:
    path: Path
    draft: Draft
    unavailable: tuple[Path, ...]
    project_id: UUID
    _snapshot: bytes

    def save(self, project: Draft) -> "ProjectFile":
        return _write(self.path, project, self.project_id, self._snapshot)


# @requirement REQ-PRJ-001
def create_project(directory: Path, project: Draft) -> ProjectFile:
    return _write(directory.resolve() / "project.json", project, uuid4(), None)


# @requirement REQ-OUT-005
def _write(
    path: Path, project: Draft, project_id: UUID, previous: bytes | None
) -> ProjectFile:
    _validate(project)
    for source in (project.film, project.csv, project.voice_dir):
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
        if previous is None:
            os.link(tmp, path)
        else:
            if path.is_symlink() or path.read_bytes() != previous:
                raise ValueError(f"Проект изменился, откройте его заново: {path}")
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
    return ProjectFile(path, project, _unavailable(project), project_id, snapshot)
