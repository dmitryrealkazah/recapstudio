"""Каталог из кэша и журнал решений для точного набора обнаружений."""

import json
import os
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any

from backend.cache.files import Files, _header, _owned
from backend.generation.transcription import _film_info
from backend.project import ProjectFile

_VERSION = "yunet-sface-v1"
type Face = dict[str, Any]
type Fields = dict[str, object]


def _encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def film_key(project: ProjectFile) -> str:
    film = project.draft.film
    if film is None or not film.is_file():
        raise ValueError("Укажите доступный MKV")
    info, changed = _film_info(film)
    identity = (
        _VERSION,
        project.project_id.hex,
        str(film),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        changed,
    )
    return "cast-" + sha256(_encode(identity)).hexdigest()


def save(
    project: ProjectFile,
    key: str,
    faces: list[Face],
    stop: Event,
    publish: Callable[[Path, Path], None],
) -> None:
    if key != film_key(project):
        raise ValueError("MKV изменился")
    files = Files(project)
    files.index()
    seen: set[str] = set()
    rows = []
    for item in faces:
        if stop.is_set():
            raise InterruptedError("Запись каталога отменена")
        face = {
            k: item[k]
            for k in ("faceId", "groupId", "frame", "timeMs", "box", "quality", "jpeg")
        }
        if (
            not re.fullmatch(r"P[0-9]+", face["groupId"])
            or not re.fullmatch(r"f[0-9]+:[0-9]+", face["faceId"])
            or not face["faceId"].startswith(f"f{face['frame']}:")
            or face["faceId"] in seen
        ):
            raise ValueError("Неверный или повторный идентификатор лица")
        seen.add(face["faceId"])
        rows.append(face)
    rows.sort(key=lambda f: (f["timeMs"], f["faceId"]))

    def checked(tmp: Path, path: Path) -> None:
        if key != film_key(project):
            raise ValueError("MKV изменился")
        publish(tmp, path)

    files.put(key, _encode(rows), stop=stop, publish=checked)


def _sample(face: Face) -> Face:
    return {k: face[k] for k in ("faceId", "timeMs", "jpeg")}


@dataclass
class _Group:
    id: str
    name: str = ""
    excluded: bool = False
    faces: dict[str, Face] = field(default_factory=dict)

    def ordered(self) -> list[Face]:
        return sorted(self.faces.values(), key=lambda f: (f["timeMs"], f["faceId"]))

    def summary(self) -> dict[str, Any]:
        rows = self.ordered()
        # По лучшему образцу из каждой части хронологического ряда.
        n = len(rows)
        parts = min(n, 5)
        samples = []
        for i in range(parts):
            chunk = rows[i * n // parts : (i + 1) * n // parts]
            samples.append(_sample(max(chunk, key=lambda f: f["quality"])))
        return {
            "id": self.id,
            "name": self.name,
            "excluded": self.excluded,
            "firstMs": rows[0]["timeMs"],
            "count": n,
            "samples": samples,
        }


def _journal(path: Path) -> bytes:
    try:
        if _owned(path, path.name) is None:
            raise ValueError(f"Не подтверждена принадлежность файла: {path}")
        data = path.read_bytes()
    except FileNotFoundError:
        return b""
    header = _header(path.name)
    body = data[len(header) + 32 :]
    if not body or data != header + sha256(header + body).digest() + body:
        raise ValueError(f"Повреждены правки персонажей: {path}")
    return body


@dataclass
class _Cast:
    path: Path
    journal: bytes
    groups: dict[str, _Group] = field(default_factory=dict)
    last_id: int = 0

    @property
    def version(self) -> str:
        return sha256(self.path.name.encode() + self.journal).hexdigest()

    def catalog(self) -> dict[str, Any]:
        groups = [g.summary() for g in self.groups.values()]
        groups.sort(key=lambda g: (-g["count"], g["firstMs"], g["id"]))
        return {"castId": self.version, "groups": groups}

    def group(self, value: object) -> _Group:
        if not isinstance(value, str) or value not in self.groups:
            raise ValueError("Неизвестный персонаж")
        return self.groups[value]

    # @requirement REQ-CAST-004
    def apply(self, fields: Fields) -> None:
        args = fields.copy()
        source = self.group(args.pop("id", None))
        action = args.pop("action", None)
        if action == "rename":
            name = args.pop("name", None)
            if (
                not isinstance(name, str)
                or not name.isprintable()
                or "<" in name
                or ">" in name
            ):
                raise ValueError("Недопустимое имя персонажа")
            source.name = name.strip()
        elif action == "exclude":
            excluded = args.pop("excluded", None)
            if not isinstance(excluded, bool):
                raise ValueError("Укажите, исключён ли персонаж")
            source.excluded = excluded
        elif action in ("merge", "move", "split"):
            ids = list(source.faces) if action == "merge" else args.pop("faceIds", None)
            if (
                not isinstance(ids, list)
                or not ids
                or not all(isinstance(i, str) and i in source.faces for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("Неверный выбор лиц")
            if action == "split":
                if len(ids) == len(source.faces):
                    raise ValueError("Оставьте хотя бы одно лицо в исходной группе")
                self.last_id += 1
                target = _Group(f"P{self.last_id:03}")
                self.groups[target.id] = target
            else:
                target = self.group(args.pop("targetId", None))
                if source is target:
                    raise ValueError("Выберите другого персонажа")
            for i in ids:
                target.faces[i] = source.faces.pop(i)
            if not source.faces:
                del self.groups[source.id]
        else:
            raise ValueError("Неизвестная правка персонажа")
        if args:
            raise ValueError("Лишние параметры правки")


# @requirement REQ-CAST-005
def _snapshot(project: ProjectFile) -> tuple[_Cast, list[Face]] | None:
    if project.draft.film is None or not project.draft.film.is_file():
        return None
    key = film_key(project)
    files = Files(project)
    files.index()
    data = files.get(key)
    if data is None:
        return None
    # Кодирование миниатюры и оценка качества меняют образцы, но не
    # принадлежность обнаружения. Порядок строк нормализован в save.
    faces: list[Face] = json.loads(data)
    digest = sha256(key.encode())
    for face in faces:
        digest.update(
            _encode([face[k] for k in ("groupId", "faceId", "frame", "timeMs", "box")])
        )
    path = project.path.with_name(
        f"recap-{project.project_id.hex}-cast-{digest.hexdigest()}.edits"
    )
    for source in (project.draft.film, project.draft.csv):
        if source is not None and source.resolve() == path:
            raise ValueError("Файл правок совпадает с исходником")
    if key != film_key(project):
        return None
    return _Cast(path, _journal(path)), faces


def _load(project: ProjectFile) -> _Cast | None:
    snapshot = _snapshot(project)
    if snapshot is None:
        return None
    result, faces = snapshot
    for face in faces:
        gid = face["groupId"]
        if gid not in result.groups:
            result.groups[gid] = _Group(gid)
            result.last_id = max(result.last_id, int(gid[1:]))
        result.groups[gid].faces[face["faceId"]] = face
    if result.journal:
        for operation in json.loads(result.journal):
            result.apply(operation)
    return result


# @requirement REQ-CAST-003
def catalog(project: ProjectFile) -> dict[str, Any] | None:
    result = _load(project)
    return result.catalog() if result else None


def cast_id(project: ProjectFile) -> str | None:
    snapshot = _snapshot(project)
    return snapshot[0].version if snapshot else None


def _current(project: ProjectFile, version: object) -> _Cast:
    result = _load(project)
    if not result or version != result.version:
        raise ValueError("Каталог устарел, обновите персонажей")
    return result


def page(project: ProjectFile, fields: Fields) -> dict[str, Any]:
    result = _current(project, fields.get("castId"))
    offset = fields.get("offset")
    if (
        type(offset) is not int
        or offset < 0
        or set(fields) != {"castId", "id", "offset"}
    ):
        raise ValueError("Неверные параметры страницы")
    rows = result.group(fields["id"]).ordered()
    return {
        "faces": [_sample(f) for f in rows[offset : offset + 48]],
        "total": len(rows),
    }


@contextmanager
def _edit_lock(project: ProjectFile) -> Iterator[None]:
    # Не блокируем сам журнал: при os.replace он меняет файловый объект.
    # Обе блокировки снимает ОС при закрытии дескриптора или гибели процесса.
    Files(project)._check()
    if sys.platform == "win32":
        import msvcrt

        # Открытый файл нельзя заменить. За EOF блокировка не мешает
        # чтению project.json, в том числе проверке снимка внутри edit.
        with project.path.open("rb") as stream:
            stream.seek(1 << 30)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            yield
    else:
        import fcntl

        # В Linux project.json можно заменить даже при открытом дескрипторе.
        fd = os.open(project.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


def edit(project: ProjectFile, fields: Fields) -> dict[str, Any]:
    with _edit_lock(project):
        operation = fields.copy()
        result = _current(project, operation.pop("castId", None))
        result.apply(operation)
        history = json.loads(result.journal or b"[]")
        history.append(operation)
        body = _encode(history)
        path = result.path
        header = _header(path.name)
        with TemporaryDirectory(dir=path.parent) as directory:
            tmp = Path(directory) / "decisions"
            tmp.write_bytes(header + sha256(header + body).digest() + body)
            if cast_id(project) != result.version:
                raise ValueError("Каталог устарел, обновите персонажей")
            if result.journal:
                os.replace(tmp, path)
            elif os.name == "nt":
                os.rename(tmp, path)
            else:
                os.link(tmp, path)
        result.journal = body
        return result.catalog()


def annotations(project: ProjectFile) -> tuple[str, dict[int, list[Face]]]:
    result = _load(project)
    if not result:
        raise ValueError("Сначала распознайте персонажей")
    frames: dict[int, list[Face]] = {}
    for group in result.groups.values():
        if not group.excluded:
            for face in group.faces.values():
                frames.setdefault(face["frame"], []).append(
                    {"id": group.id, "name": group.name, "box": face["box"]}
                )
    if not frames:
        raise ValueError("Нет персонажей для пересказа")
    return result.version, frames
