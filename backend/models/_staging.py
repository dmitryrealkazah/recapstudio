"""Один установщик на каталог данных. Восстановление только под его блокировкой."""

import os
import re
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from backend.models.catalog import InstallBundle

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


class Busy(Exception):
    pass


def _reparse(info: os.stat_result) -> bool:
    return sys.platform == "win32" and bool(
        info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _directory(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISDIR(info.st_mode) and not _reparse(info)


def _regular(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not _reparse(info)


@contextmanager
def exclusive(root: Path) -> Iterator[None]:
    for path in (root.parent, root):
        path.mkdir(parents=True, exist_ok=True)
        if not _directory(path):
            raise OSError("Некорректный каталог моделей")
    # Не удаляем файл блокировки: другой процесс может уже держать его открытым.
    lock = root.parent / ".models.lock"
    if os.path.lexists(lock) and not _regular(lock):
        raise OSError("Некорректный файл блокировки")
    with lock.open("a+b") as stream:
        stream.seek(0)
        try:
            if sys.platform == "win32":
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Busy from exc
        yield


def _signature(work: Path, bundle: InstallBundle) -> bytes:
    return f"RecapStudio:1:{work.name}:{bundle.model.bundle_id}:{bundle.model.revision}".encode()


def known_pair(path: Path, bundle: InstallBundle) -> bool:
    names = {file.filename for file in bundle.files} | {".verified"}
    return _directory(path) and all(
        item.name in names and _regular(item) for item in path.iterdir()
    )


def remove_pair(path: Path, bundle: InstallBundle) -> None:
    if known_pair(path, bundle):
        for file in bundle.files:
            (path / file.filename).unlink(missing_ok=True)
        (path / ".verified").unlink(missing_ok=True)
        path.rmdir()


def _recover(work: Path, bundle: InstallBundle) -> None:
    if not _directory(work):
        return
    names = {item.name for item in work.iterdir()}
    marker = work / ".owner"
    if (
        names - {".owner", "pair", "damaged"}
        or ".owner" not in names
        or not _regular(marker)
    ):
        return
    signature = _signature(work, bundle)
    with marker.open("rb") as stream:
        if stream.read(len(signature) + 1) != signature:
            return
    if "damaged" in names:
        # Прерывание между двумя rename. Никогда не удаляем найденную копию.
        original = work.parent / bundle.model.revision
        backup = work / "damaged"
        if os.path.lexists(original) or not known_pair(backup, bundle):
            return
        backup.rename(original)
    if "pair" in names:
        remove_pair(work / "pair", bundle)
        if os.path.lexists(work / "pair"):
            return
    marker.unlink()
    work.rmdir()


def recover(root: Path, candidates: tuple[InstallBundle, ...]) -> None:
    for work in root.iterdir():
        match = re.fullmatch(r"\.recap-download-([a-f0-9]{40})-[a-f0-9]{32}", work.name)
        if match:
            for bundle in candidates:
                if match[1] == bundle.model.revision:
                    _recover(work, bundle)


@contextmanager
def attempt(root: Path, bundle: InstallBundle) -> Iterator[Path]:
    work = root / f".recap-download-{bundle.model.revision}-{uuid4().hex}"
    work.mkdir()
    (work / ".owner").write_bytes(_signature(work, bundle))
    try:
        pair = work / "pair"
        pair.mkdir()
        yield pair
    finally:
        _recover(work, bundle)
