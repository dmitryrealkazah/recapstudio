"""Плоское хранилище: не считаем весь каталог cache собственностью приложения."""

import os
import re
import stat
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Event
from uuid import uuid4

from backend.project import ProjectFile


@dataclass(frozen=True)
class CacheReport:
    size_bytes: int
    errors: tuple[str, ...]


def _linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _header(name: str) -> bytes:
    return f"RecapStudio/1 {name}\n".encode("ascii")


def publish_new(pending: Path, final: Path) -> None:
    if os.name == "nt":
        os.rename(pending, final)
    else:
        # В отличие от rename на POSIX, link не заменит занятый путь.
        # Files.put удалит временную ссылку до снятия блокировки.
        os.link(pending, final)


def _owned(path: Path, name: str) -> int | None:
    info = path.lstat()
    if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        return None
    header = _header(name)
    with path.open("rb") as stream:
        return info.st_size if stream.read(len(header)) == header else None


class Files:
    def __init__(self, project: ProjectFile):
        self.project = project
        self.root = project.path.parent / "cache"
        self.prefix = f"recap-{project.project_id.hex}-"
        self.pattern = re.compile(
            rf"({self.prefix}((?:pts|cuts|png|selection|transcript|dialogue|audit|cast|scenes|narrative|continuity|recheck|insight|voicemap)-[0-9a-f]{{64}})-([0-9]+)\.bin)"
            r"(?:\.[0-9a-f]{32}\.tmp)?"
        )
        self._slots: dict[str, int] = {}

    def _check(self, *, create: bool = False) -> bool:
        path = self.project.path
        if (
            path.parent.resolve(strict=True) != path.parent
            or _linked(path.lstat())
            or path.read_bytes() != self.project._snapshot
        ):
            raise ValueError(f"Проект изменился, откройте его заново: {path}")
        try:
            info = self.root.lstat()
        except FileNotFoundError:
            if not create:
                return False
            self.root.mkdir()
            return True
        if _linked(info) or not stat.S_ISDIR(info.st_mode) or self.root.is_mount():
            raise ValueError(f"Небезопасный каталог кэша: {self.root}")
        try:
            (self.root / "project.json").lstat()
        except FileNotFoundError:
            return True
        raise ValueError(f"В каталоге кэша другой проект: {self.root}")

    def index(self) -> None:
        if self._check():
            for path in self.root.iterdir():
                match = self.pattern.fullmatch(path.name)
                if match and path.suffix == ".bin":
                    key = match[2]
                    self._slots[key] = max(self._slots.get(key, 0), int(match[3]))

    def keys(self, kind: str) -> list[str]:
        return [key for key in self._slots if key.startswith(kind + "-")]

    def _path(self, key: str, slot: int | None = None) -> Path:
        if slot is None:
            slot = self._slots.get(key, 0)
        return self.root / f"{self.prefix}{key}-{slot}.bin"

    def _slot(self, key: str) -> Path:
        # Не затираем чужой файл или запись с утраченным заголовком.
        while True:
            path = self._path(key)
            try:
                if _owned(path, path.name) is not None:
                    return path
            except FileNotFoundError:
                return path
            self._slots[key] = self._slots.get(key, 0) + 1

    def get(self, key: str) -> bytes | None:
        if not self._check():
            return None
        path = self._path(key)
        try:
            if _owned(path, path.name) is None:
                return None
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        header = _header(path.name)
        data = raw[len(header) + 32 :]
        if raw.startswith(header + sha256(header + data).digest()):
            return data
        return None

    # @requirement REQ-CACHE-007
    def put(
        self,
        key: str,
        data: bytes,
        *,
        stop: Event | None = None,
        publish: Callable[[Path, Path], None] | None = None,
        fresh_slot: bool = False,
    ) -> None:
        self._check(create=True)
        # При первой публикации занятый слот может содержать повреждённую
        # запись. До проверки версии в publish оставляем старый индекс для get.
        if fresh_slot and key in self._slots:
            slot = self._slots[key] + 1
            path = self._path(key, slot)
        else:
            path = self._slot(key)
            slot = self._slots.get(key, 0)
        header = _header(path.name)
        tmp = path.with_suffix(f".bin.{uuid4().hex}.tmp")
        stream = tmp.open("xb")
        try:
            with stream:
                stream.write(header)
                stream.write(sha256(header + data).digest())
                stream.write(data)
            if stop is not None and stop.is_set():
                raise InterruptedError("Запись кэша отменена")
            if publish is None:
                os.replace(tmp, path)
            else:
                publish(tmp, path)
            self._slots[key] = slot
        finally:
            tmp.unlink(missing_ok=True)

    def scan(self, *, delete: bool) -> CacheReport:
        errors = []
        size = 0
        if self._check():
            for path in self.root.iterdir():
                match = self.pattern.fullmatch(path.name)
                if not match:
                    continue
                try:
                    length = _owned(path, match[1])
                    if length is None:
                        errors.append(f"Не подтверждена принадлежность: {path}")
                    elif delete:
                        path.unlink()
                    else:
                        size += length
                except OSError as exc:
                    errors.append(f"{path}: {exc}")
        return CacheReport(size, tuple(errors))


@contextmanager
def project_lock(project: ProjectFile) -> Iterator[None]:
    """Общая блокировка от проверки входов до публикации, без повторного захвата."""
    Files(project)._check()
    if sys.platform == "win32":
        import msvcrt

        # Открытый файл нельзя заменить. За EOF блокировка не мешает
        # чтению project.json, в том числе проверке снимка внутри операции.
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


# @requirement REQ-CACHE-008
def cache_size(project: ProjectFile) -> CacheReport:
    return Files(project).scan(delete=False)


# @requirement REQ-CACHE-009
def clear_cache(project: ProjectFile) -> CacheReport:
    with project_lock(project):
        files = Files(project)
        attempt = files.scan(delete=True)
        remaining = files.scan(delete=False)
    errors = tuple(dict.fromkeys(attempt.errors + remaining.errors))
    return CacheReport(remaining.size_bytes, errors)
