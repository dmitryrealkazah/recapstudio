"""Локальные пары GGUF для испытаний S06."""

import errno
import hashlib
import os
import shutil
import stat
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from http.client import HTTPException, HTTPMessage
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import IO, Literal
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from backend.contracts import ModelVersion
from backend.models.catalog import CANDIDATES, Bundle

Stage = Literal["download", "verify"]
Progress = Callable[[Stage, int, int, str], None]
Status = Literal["available", "downloaded", "damaged"]
_BLOCK = 1024 * 1024


@dataclass(frozen=True)
class Entry:
    bundle: Bundle
    status: Status


class ModelError(Exception):
    pass


class Cancelled(ModelError):
    pass


class Damaged(ModelError):
    pass


def _find(model: ModelVersion) -> Bundle:
    for bundle in CANDIDATES:
        if bundle.model == model:
            return bundle
    raise ModelError("Неизвестный комплект модели или ревизия.")


# @requirement REQ-MDL-003
def _directory(bundle: Bundle) -> Path:
    if os.name == "nt":
        base = os.getenv("LOCALAPPDATA")
        if not base or not Path(base).is_absolute():
            raise ModelError("Не определён каталог LOCALAPPDATA.")
        root = Path(base)
    else:
        root = Path(os.getenv("XDG_DATA_HOME", ""))
        if not root.is_absolute():
            root = Path.home() / ".local/share"
    return root / "RecapStudio/models" / bundle.model.revision


def _snapshot(directory: Path, bundle: Bundle) -> bytes:
    if not stat.S_ISDIR(directory.lstat().st_mode) or directory.is_junction():
        raise Damaged("Некорректный каталог комплекта.")
    records = []
    for weights in (bundle.language, bundle.mmproj):
        info = (directory / weights.filename).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != weights.size_bytes:
            raise Damaged(f"Неверный размер или тип файла {weights.filename}.")
        records.append((weights, info.st_ino, info.st_mtime_ns))
    return repr(records).encode()


def _status(bundle: Bundle) -> Status:
    directory = _directory(bundle)
    try:
        try:
            directory.lstat()
        except FileNotFoundError:
            return "available"
        snapshot = _snapshot(directory, bundle)
        marker = directory / ".verified"
        if stat.S_ISREG(marker.lstat().st_mode):
            with marker.open("rb") as stream:
                if stream.read(len(snapshot) + 1) == snapshot:
                    return "downloaded"
    except (OSError, Damaged):
        pass
    return "damaged"


def list_models() -> tuple[Entry, ...]:
    return tuple(Entry(bundle, _status(bundle)) for bundle in CANDIDATES)


class _Redirect(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> Request | None:
        url = urlsplit(newurl)
        host = url.hostname or ""
        if url.scheme != "https" or not (
            host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))
        ):
            raise ModelError("Недопустимое перенаправление при загрузке модели.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check(cancel: Event) -> None:
    if cancel.is_set():
        raise Cancelled("Операция отменена.")


def _process(
    directory: Path,
    bundle: Bundle,
    stage: Stage,
    cancel: Event,
    progress: Progress | None,
) -> None:
    current = 0
    model = bundle.model
    for weights in (bundle.language, bundle.mmproj):
        name = weights.filename
        path = directory / name
        _check(cancel)
        if progress:
            progress(stage, current, bundle.size_bytes, name)
        _check(cancel)
        next_update = time.monotonic() + 0.1
        end = current + weights.size_bytes
        digest = hashlib.sha256()
        with ExitStack() as stack:
            if stage == "download":
                url = f"https://huggingface.co/{model.bundle_id}/resolve/{model.revision}/{name}"
                source = stack.enter_context(
                    build_opener(_Redirect()).open(url, timeout=30)
                )
                target = stack.enter_context(path.open("xb"))
            else:
                source = stack.enter_context(path.open("rb"))
                target = None
            while True:
                _check(cancel)
                block = source.read1(_BLOCK)
                if not block:
                    break
                current += len(block)
                if current > end:
                    raise Damaged(f"Превышен размер файла {name}.")
                if target is not None:
                    target.write(block)
                else:
                    digest.update(block)
                if progress and current < end and time.monotonic() >= next_update:
                    progress(stage, current, bundle.size_bytes, name)
                    next_update = time.monotonic() + 0.1
        if current != end:
            raise Damaged(f"Файл {name} получен не полностью.")
        if stage == "verify" and digest.hexdigest() != weights.sha256:
            raise Damaged(f"Не совпадает SHA-256 файла {name}.")
        if progress:
            progress(stage, current, bundle.size_bytes, name)
        _check(cancel)


def _verify(
    directory: Path, bundle: Bundle, cancel: Event, progress: Progress | None
) -> bytes:
    before = _snapshot(directory, bundle)
    try:
        _process(directory, bundle, "verify", cancel, progress)
    except Damaged:
        # Подмена с сохранённым временем записи обманывает быструю проверку.
        marker = directory / ".verified"
        if marker.is_file() and not marker.is_symlink():
            with marker.open("rb") as stream:
                matches = stream.read(len(before) + 1) == before
            if matches:
                marker.unlink()
        raise
    if before != _snapshot(directory, bundle):
        raise Damaged("Файлы изменились во время проверки.")
    return before


# @requirement REQ-RUN-001
def verified_paths(model: ModelVersion) -> tuple[Path, Path]:
    bundle = _find(model)
    directory = _directory(bundle)
    if _status(bundle) == "available":
        raise ModelError(
            f"Скачайте {model.bundle_id} ({model.revision}) в разделе «Модели»."
        )
    try:
        _verify(directory, bundle, Event(), None)
    except OSError:
        raise Damaged("Не удалось прочитать комплект модели.") from None
    return directory / bundle.language.filename, directory / bundle.mmproj.filename


def _publish(staging: Path, directory: Path, bundle: Bundle) -> None:
    backup = staging.parent / "damaged"
    if directory.exists():
        names = {bundle.language.filename, bundle.mmproj.filename, ".verified"}
        if (
            directory.is_symlink()
            or directory.is_junction()
            or not directory.is_dir()
            or any(
                item.name not in names or not stat.S_ISREG(item.lstat().st_mode)
                for item in directory.iterdir()
            )
        ):
            raise ModelError("В каталоге модели обнаружены посторонние данные.")
        directory.rename(backup)
    try:
        staging.rename(directory)
    except OSError:
        if backup.exists():
            backup.rename(directory)
        raise


# @requirement REQ-MDL-001
def download(
    model: ModelVersion, cancel: Event, progress: Progress | None = None
) -> Entry:
    bundle = _find(model)
    directory = _directory(bundle)
    _check(cancel)
    try:
        if _status(bundle) != "available":
            try:
                snapshot = _verify(directory, bundle, cancel, progress)
            except (Damaged, FileNotFoundError):
                pass
            else:
                if _status(bundle) != "downloaded":
                    with TemporaryDirectory(dir=directory.parent) as temp:
                        marker = Path(temp) / ".verified"
                        marker.write_bytes(snapshot)
                        marker.replace(directory / marker.name)
                return Entry(bundle, "downloaded")
        directory.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(directory.parent).free < bundle.size_bytes:
            raise ModelError("Недостаточно места для комплекта модели.")
        with TemporaryDirectory(dir=directory.parent) as temp:
            staging = Path(temp) / "pair"
            staging.mkdir()
            _process(staging, bundle, "download", cancel, progress)
            snapshot = _verify(staging, bundle, cancel, progress)
            (staging / ".verified").write_bytes(snapshot)
            _check(cancel)
            _publish(staging, directory, bundle)
    except (OSError, HTTPException, ValueError) as error:
        _check(cancel)
        if isinstance(error, OSError) and error.errno == errno.ENOSPC:
            raise ModelError("Недостаточно места для комплекта модели.") from None
        raise ModelError(
            "Не удалось загрузить модель. Проверьте сеть и доступ к диску."
        ) from None
    return Entry(bundle, "downloaded")
