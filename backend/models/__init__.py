"""Общее хранилище пар GGUF и комплектов распознавания речи и лиц."""

import errno
import hashlib
import json
import logging
import os
import shutil
import stat
import time
from collections.abc import Callable, Generator, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from http.client import HTTPException, HTTPMessage, HTTPResponse, IncompleteRead
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event
from typing import IO, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from backend.contracts import ModelVersion, Weights
from backend.models import _staging, storage
from backend.models.catalog import CANDIDATES, Bundle, InstallBundle
from backend.models.comparison import COMPARISON_BUNDLES
from backend.models.face_catalog import FACE, FaceBundle
from backend.models.speech_catalog import (
    ALIGNMENT,
    GIGAAM,
    SPEECH_BUNDLES,
    SpeechBundle,
)

Stage = Literal["download", "verify"]
Progress = Callable[[Stage, int, int, str], None]
Status = Literal["available", "downloaded", "damaged"]
_BLOCK = 1024 * 1024
_ATTEMPTS = 3
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Entry:
    bundle: Bundle
    status: Status


@dataclass(frozen=True)
class SpeechEntry:
    bundle: SpeechBundle
    status: Status


@dataclass(frozen=True)
class FaceEntry:
    bundle: FaceBundle
    status: Status


class ModelError(Exception):
    pass


class Cancelled(ModelError):
    pass


class Damaged(ModelError):
    pass


def _find[B: InstallBundle](model: ModelVersion, candidates: tuple[B, ...]) -> B:
    for bundle in candidates:
        if bundle.model == model:
            return bundle
    raise ModelError("Неизвестный комплект модели или ревизия.")


# @requirement REQ-MDL-003
# @requirement REQ-ASR-005
def standard_root() -> Path:
    if os.name == "nt":
        base = os.getenv("LOCALAPPDATA")
        if not base or not Path(base).is_absolute():
            raise ModelError("Не определён каталог LOCALAPPDATA.")
        root = Path(base)
    else:
        root = Path(os.getenv("XDG_DATA_HOME", ""))
        if not root.is_absolute():
            root = Path.home() / ".local/share"
    return root / "RecapStudio/models"


def _directory(bundle: InstallBundle) -> Path:
    return standard_root() / bundle.model.revision


@dataclass(frozen=True)
class Location:
    directory: Path | None
    default: Path
    snapshot: bytes | None = None


def _record(bundle: InstallBundle) -> Path:
    model = bundle.model
    key = hashlib.blake2b(model.bundle_id.encode(), digest_size=16).hexdigest()
    return _directory(bundle).parent.parent / f"model-{key}-{model.revision}.json"


# @requirement REQ-MDL-012
def location(bundle: InstallBundle) -> Location:
    default = _directory(bundle)
    record = _record(bundle)
    try:
        if not stat.S_ISREG(record.lstat().st_mode):
            raise ValueError
        data = json.loads(record.read_bytes())
        if not isinstance(data["directory"], str):
            raise TypeError
        path = Path(data["directory"])
        if not path.is_absolute() or "\0" in str(path):
            raise ValueError
        return Location(path, default, bytes.fromhex(data["snapshot"]))
    except FileNotFoundError:
        return Location(default, default)
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        # Не подменяем нечитаемую привязку даже исправной стандартной копией.
        return Location(None, default)


def _remember(
    bundle: InstallBundle, directory: Path, snapshot: bytes, cancel: Event
) -> None:
    record = _record(bundle)
    data = {"directory": str(directory), "snapshot": snapshot.hex()}
    with NamedTemporaryFile(dir=record.parent, delete_on_close=False) as stream:
        stream.write(json.dumps(data).encode())
        stream.close()
        _check(cancel)
        Path(stream.name).replace(record)


def _snapshot(directory: Path, bundle: InstallBundle) -> bytes:
    if not stat.S_ISDIR(directory.lstat().st_mode) or directory.is_junction():
        raise Damaged("Некорректный каталог комплекта.")
    # Как в generation.gigaam._verified_code: комплект содержит исполняемый код.
    if bundle.model.bundle_id == GIGAAM.model.bundle_id:
        allowed = {directory / file.filename for file in bundle.files}
        if set(directory.iterdir()) - allowed - {directory / ".verified"}:
            raise Damaged("Посторонние файлы в каталоге GigaAM.")
    if bundle.model == ALIGNMENT.model:
        # Transformers ищет также необязательные конфигурации и адаптеры.
        allowed_names = {w.filename for w in bundle.files} | {".verified", "README.md"}
        if any(path.name not in allowed_names for path in directory.iterdir()):
            raise Damaged("Посторонние файлы в каталоге выравнивания.")
    records = []
    for weights in bundle.files:
        try:
            info = (directory / weights.filename).lstat()
        except FileNotFoundError:
            raise Damaged(f"Отсутствует файл {weights.filename}.") from None
        if not stat.S_ISREG(info.st_mode) or info.st_size != weights.size_bytes:
            raise Damaged(f"Неверный размер или тип файла {weights.filename}.")
        records.append((weights, info.st_ino, info.st_mtime_ns))
    return repr(records).encode()


def status(bundle: InstallBundle, selected: Location) -> Status:
    if selected.directory is None:
        return "damaged"
    if selected.snapshot is None:
        return _default_status(bundle)
    try:
        if _snapshot(selected.directory, bundle) == selected.snapshot:
            return "downloaded"
    except (OSError, Damaged):
        pass
    return "damaged"


def _default_status(bundle: InstallBundle) -> Status:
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
    return tuple(
        Entry(bundle, status(bundle, location(bundle))) for bundle in CANDIDATES
    )


# @requirement REQ-ASR-002
def list_speech_models() -> tuple[SpeechEntry, ...]:
    return tuple(
        SpeechEntry(bundle, status(bundle, location(bundle)))
        for bundle in SPEECH_BUNDLES
    )


def face_model() -> FaceEntry:
    return FaceEntry(FACE, status(FACE, location(FACE)))


def install_bundles() -> tuple[InstallBundle, ...]:
    return (*CANDIDATES, *SPEECH_BUNDLES, ALIGNMENT, FACE, *COMPARISON_BUNDLES.values())


class _Redirect(HTTPRedirectHandler):
    def __init__(self, filename: str = "модели") -> None:
        super().__init__()
        self.filename = filename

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
            raise ModelError(
                f"Недопустимое перенаправление при загрузке {self.filename}."
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check(cancel: Event) -> None:
    if cancel.is_set():
        raise Cancelled("Операция отменена.")


class _TemporaryNetworkError(ModelError):
    pass


def _network_blocks(url: str, name: str, cancel: Event) -> Generator[bytes]:
    # Только сетевые операции: ошибки записи на диск не должны вызывать повтор.
    try:
        with build_opener(_Redirect(name)).open(url, timeout=30) as source:
            _check(cancel)
            while block := source.read1(_BLOCK):
                yield block
            # HTTPResponse.read1 при обрыве до Content-Length может вернуть EOF.
            if isinstance(source, HTTPResponse) and source.length:
                raise ConnectionResetError
    except HTTPError as error:
        error.close()
        _check(cancel)
        message = f"Не удалось скачать {name}: HTTP {error.code}."
        if 500 <= error.code < 600:
            raise _TemporaryNetworkError(message) from None
        raise ModelError(message) from None
    except (OSError, HTTPException, ValueError) as error:
        _check(cancel)
        reason = error.reason if isinstance(error, URLError) else error
        if isinstance(reason, TimeoutError) or reason in ("timeout", "timed out"):
            raise _TemporaryNetworkError(
                f"Истекло время ожидания при скачивании {name}."
            ) from None
        if isinstance(reason, (ConnectionError, IncompleteRead)):
            raise _TemporaryNetworkError(
                f"Соединение прервано при скачивании {name}."
            ) from None
        raise ModelError(f"Ошибка сети при скачивании {name}.") from None


def _disk_error(error: OSError, message: str) -> ModelError:
    if error.errno == errno.ENOSPC:
        return ModelError("Недостаточно места для комплекта модели.")
    return ModelError(message)


# @requirement REQ-ASR-003
def _process(
    directory: Path,
    bundle: InstallBundle,
    stage: Stage,
    cancel: Event,
    progress: Progress | None,
    source_directory: Path | None = None,
) -> None:
    current = 0
    for weights in bundle.files:
        name = weights.filename
        path = directory / name
        _check(cancel)
        try:
            for attempt in range(1, _ATTEMPTS + 1):
                try:
                    _process_file(
                        path,
                        bundle,
                        weights,
                        stage,
                        current,
                        cancel,
                        progress,
                        source_directory,
                    )
                    break
                except _TemporaryNetworkError:
                    _check(cancel)
                    if stage != "download" or attempt == _ATTEMPTS:
                        raise
                    path.unlink()
                    cancel.wait(0.5)
                    _check(cancel)
        except OSError as error:
            action = "записать" if stage == "download" else "прочитать"
            raise _disk_error(error, f"Не удалось {action} файл {name}.") from None
        current += weights.size_bytes
        if progress:
            progress(stage, current, bundle.size_bytes, name)
        _check(cancel)


def _process_file(
    path: Path,
    bundle: InstallBundle,
    weights: Weights,
    stage: Stage,
    current: int,
    cancel: Event,
    progress: Progress | None,
    source_directory: Path | None = None,
) -> None:
    name = weights.filename
    if progress:
        progress(stage, current, bundle.size_bytes, name)
    _check(cancel)
    next_update = time.monotonic() + 0.1
    end = current + weights.size_bytes
    digest = hashlib.sha256()
    blocks: Iterator[bytes]
    with ExitStack() as stack:
        if stage == "download":
            target = stack.enter_context(path.open("xb"))
            if source_directory is None:
                blocks = stack.enter_context(
                    closing(_network_blocks(bundle.url(weights), name, cancel))
                )
            else:
                source = stack.enter_context((source_directory / name).open("rb"))
                blocks = iter(lambda: source.read1(_BLOCK), b"")
        else:
            source = stack.enter_context(path.open("rb"))
            blocks = iter(lambda: source.read1(_BLOCK), b"")
            target = None
        for block in blocks:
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
            _check(cancel)
    if current != end:
        raise Damaged(f"Файл {name} получен не полностью.")
    if stage == "verify" and digest.hexdigest() != weights.sha256:
        raise Damaged(f"Не совпадает SHA-256 файла {name}.")


def _verify(
    directory: Path,
    bundle: InstallBundle,
    cancel: Event,
    progress: Progress | None,
    *,
    managed: bool = False,
) -> bytes:
    before = _snapshot(directory, bundle)
    try:
        _process(directory, bundle, "verify", cancel, progress)
    except Damaged:
        if not managed:
            raise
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


def _verified_directory(bundle: InstallBundle, cancel: Event) -> Path:
    model = bundle.model
    selected = location(bundle)
    directory = selected.directory
    if directory is None:
        raise Damaged("Не удалось прочитать расположение модели. Укажите папку заново.")
    if selected.snapshot is None and _default_status(bundle) == "available":
        raise ModelError(
            f"Скачайте {model.bundle_id} ({model.revision}) в разделе «Модели»."
        )
    try:
        _verify(directory, bundle, cancel, None, managed=selected.snapshot is None)
    except Damaged:
        if selected.snapshot:
            # Не трогаем чужой .verified даже при подмене с сохранением mtime.
            try:
                with _staging.exclusive(selected.default.parent):
                    if location(bundle) == selected:
                        _remember(bundle, directory, b"", cancel)
            except (OSError, _staging.Busy):
                logger.warning("Не удалось отметить повреждение модели.")
        raise
    except OSError:
        raise Damaged(
            "Не удалось прочитать комплект модели. Укажите папку заново."
        ) from None
    return directory


# @requirement REQ-RUN-001
def verified_paths(model: ModelVersion) -> tuple[Path, Path]:
    bundle = _find(model, CANDIDATES)
    directory = _verified_directory(bundle, Event())
    return directory / bundle.language.filename, directory / bundle.mmproj.filename


# @requirement REQ-ASR-004
def verified_speech_paths(
    model: ModelVersion, cancel: Event | None = None
) -> tuple[Path, ...]:
    """Проверить SHA-256 без сети и вернуть пути в порядке SpeechBundle.files."""
    bundle = _find(model, SPEECH_BUNDLES)
    directory = _verified_directory(bundle, cancel or Event())
    return tuple(directory / file.filename for file in bundle.files)


# @requirement REQ-ASR-004
def verified_alignment_directory(stop: Event) -> Path:
    return _verified_directory(ALIGNMENT, stop)


# @requirement REQ-ASR-004
@contextmanager
def alignment_copy(
    directory: Path, owner: os.stat_result, stop: Event
) -> Iterator[Path]:
    """Transformers открывает файлы по очереди: даём ему только проверенную копию."""

    def snapshot() -> bytes:
        _check(stop)
        if location(ALIGNMENT).directory != directory or not os.path.samestat(
            owner, directory.lstat()
        ):
            raise Damaged("Изменилась папка комплекта выравнивания.")
        return _snapshot(directory, ALIGNMENT)

    before = snapshot()
    with TemporaryDirectory(prefix="recap-weights-") as root, ExitStack() as cleanup:
        private, _ = _fetch(Path(root), ALIGNMENT, stop, None, cleanup, directory)
        if snapshot() != before:
            raise Damaged("Комплект выравнивания изменился во время копирования.")
        yield private
        if snapshot() != before:
            raise Damaged("Комплект изменился во время выравнивания.")


# @requirement REQ-CAST-001
# @requirement REQ-FACT-006
def verified_comparison_path(key: str, stop: Event) -> Path:
    """Проверить выбранные веса без сети и без загрузки остальных моделей."""
    _check(stop)
    bundle = COMPARISON_BUNDLES.get(key)
    if bundle is None:
        raise ModelError("Неизвестная модель сравнения.")
    (weights,) = bundle.files
    return _verified_directory(bundle, stop) / weights.filename


# @requirement REQ-CAST-001
# @requirement REQ-GEN-002
def verified_face_paths(stop: Event) -> tuple[Path, Path]:
    """Проверить оба SHA-256 без сети и вернуть сначала YuNet, затем SFace."""
    _check(stop)
    try:
        directory = _verified_directory(FACE, stop)
    except Cancelled:
        raise
    except ModelError as error:
        raise type(error)(f"Распознавание лиц недоступно. {error}") from error
    yunet, sface = FACE.files
    return directory / yunet.filename, directory / sface.filename


def _publish(staging: Path, directory: Path, bundle: InstallBundle) -> Path | None:
    backup = staging.parent / "damaged"
    if not os.path.lexists(directory):
        staging.rename(directory)
        return None
    if os.path.lexists(backup) or not _staging.known_pair(directory, bundle):
        raise ModelError("В каталоге модели обнаружены посторонние данные.")
    directory.rename(backup)
    try:
        staging.rename(directory)
    except OSError:
        if not os.path.lexists(directory):
            backup.rename(directory)
        raise
    return backup


# @requirement REQ-MDL-001
# @requirement REQ-ASR-002
def download(
    model: ModelVersion,
    cancel: Event,
    progress: Progress | None = None,
    *,
    destination: Path | None = None,
    existing: Path | None = None,
    copy_to: Path | None = None,
) -> Entry | SpeechEntry | FaceEntry:
    candidates = install_bundles()
    bundle = _find(model, candidates)
    result: Entry | SpeechEntry | FaceEntry
    if isinstance(bundle, Bundle):
        result = Entry(bundle, "downloaded")
    elif isinstance(bundle, SpeechBundle):
        result = SpeechEntry(bundle, "downloaded")
    else:
        result = FaceEntry(bundle, "downloaded")
    paths = (destination, existing, copy_to)
    if sum(path is not None for path in paths) > 1:
        raise ModelError("Выберите только одну папку.")
    for path in paths:
        if path is not None and (not path.is_absolute() or "\0" in str(path)):
            raise ModelError("Укажите полный путь к папке.")
    directory = _directory(bundle)
    _check(cancel)
    installed = False
    try:
        with ExitStack() as cleanup:
            cleanup.enter_context(_staging.exclusive(directory.parent))
            if not any(paths):
                root = storage.configured(directory.parent)
                if root is not None:
                    destination = storage.parent(root, bundle)
            if existing is not None:
                _attach(existing, bundle, cancel, progress)
            elif copy_to is not None:
                _copy_to(copy_to, bundle, cancel, progress, cleanup)
            elif destination is not None:
                _download_to(destination, bundle, cancel, progress, cleanup)
            elif _protected_default(bundle):
                _attach(directory, bundle, cancel, progress)
            else:
                # @requirement REQ-CAST-001
                for candidate in candidates:
                    try:
                        _staging.recover(directory.parent, (candidate,))
                    except OSError:
                        if candidate is bundle:
                            raise
                        logger.warning(
                            "Отложено восстановление комплекта %s.",
                            candidate.model.bundle_id,
                        )
                _check(cancel)
                _install(directory, bundle, cancel, progress, cleanup)
                _protection(bundle).unlink(missing_ok=True)
                _record(bundle).unlink(missing_ok=True)
            # С этого момента остаётся только очистка, в том числе при позднем stop.
            installed = True
    except _staging.Busy:
        raise ModelError(
            "В другом процессе уже выполняется установка модели."
        ) from None
    except (OSError, HTTPException, ValueError) as error:
        if installed:
            logger.warning(
                "Модель установлена, но не удалось завершить очистку временных данных."
            )
            return result
        _check(cancel)
        if isinstance(error, OSError):
            raise _disk_error(
                error, "Нет доступа к хранилищу моделей на диске."
            ) from None
        raise ModelError("Не удалось установить комплект модели.") from None
    return result


def _protection(bundle: InstallBundle) -> Path:
    # Не часть текущей привязки: выбор другой папки не передаёт нам старую.
    return _record(bundle).with_suffix(".external")


def _protected_default(bundle: InstallBundle) -> bool:
    selected = location(bundle)
    try:
        selected.default.lstat()
    except FileNotFoundError:
        return False
    try:
        _protection(bundle).lstat()
    except FileNotFoundError:
        return selected.directory is None or (
            selected.snapshot is not None and selected.directory == selected.default
        )
    return True


# @requirement REQ-MDL-011
def _attach(
    directory: Path, bundle: InstallBundle, cancel: Event, progress: Progress | None
) -> None:
    try:
        snapshot = _verify(directory, bundle, cancel, progress)
    except Damaged:
        selected = location(bundle)
        if selected.directory == directory and selected.snapshot:
            _remember(bundle, directory, b"", cancel)
        raise
    except OSError:
        raise Damaged("Папка комплекта недоступна. Укажите путь заново.") from None
    try:
        is_default = _directory(bundle).samefile(directory)
    except FileNotFoundError:
        is_default = False
    if is_default:
        try:
            _protection(bundle).touch(exist_ok=False)
        except FileExistsError:
            pass
    _remember(bundle, directory, snapshot, cancel)


def _prepare_root(root: Path) -> None:
    resolved = root.resolve()
    if ".." in root.parts:
        raise ModelError("Укажите прямой путь к папке назначения.")
    for candidate in install_bundles():
        selected = location(candidate)
        for path in {selected.directory, selected.default}:
            if path is not None and resolved.is_relative_to(path.resolve()):
                raise ModelError("Выберите папку вне комплектов моделей.")
    root.mkdir(parents=True, exist_ok=True)
    if not stat.S_ISDIR(root.lstat().st_mode) or root.is_junction():
        raise ModelError("Некорректная папка назначения.")


def _publish_external(
    staging: Path,
    directory: Path,
    bundle: InstallBundle,
    snapshot: bytes,
    cancel: Event,
) -> None:
    owner = staging.lstat()
    _check(cancel)
    if os.path.lexists(directory):
        raise ModelError("Папка ревизии уже существует.")
    staging.rename(directory)
    try:
        _remember(bundle, directory, snapshot, cancel)
    except Exception:
        # Возвращаем только собственный неизменённый комплект под очистку attempt.
        try:
            if (
                os.path.samestat(owner, directory.lstat())
                and {p.name for p in directory.iterdir()}
                == {w.filename for w in bundle.files}
                and _snapshot(directory, bundle) == snapshot
                and not os.path.lexists(staging)
            ):
                directory.rename(staging)
        except (OSError, Damaged):
            logger.warning("Не удалось вернуть копию во временную папку.")
        raise


# @requirement REQ-MDL-015
def _copy_to(
    root: Path,
    bundle: InstallBundle,
    cancel: Event,
    progress: Progress | None,
    cleanup: ExitStack,
) -> None:
    selected = location(bundle)
    source = selected.directory
    if source is None or status(bundle, selected) != "downloaded":
        raise Damaged("Сначала подключите исправный комплект модели.")
    directory = root / bundle.model.revision
    if os.path.lexists(directory):
        raise ModelError("Папка ревизии уже существует.")
    _prepare_root(root)
    # Проверяем SHA-256 именно записанных байтов, не меняя даже маркер источника.
    before = _snapshot(source, bundle)
    staging, snapshot = _fetch(root, bundle, cancel, progress, cleanup, source)
    if before != _snapshot(source, bundle):
        raise Damaged("Файлы изменились во время копирования.")
    _publish_external(staging, directory, bundle, snapshot, cancel)


# @requirement REQ-MDL-010
def _download_to(
    root: Path,
    bundle: InstallBundle,
    cancel: Event,
    progress: Progress | None,
    cleanup: ExitStack,
) -> None:
    _prepare_root(root)
    directory = root / bundle.model.revision
    # В выбранной папке совпадение имён не означает владение файлами.
    if os.path.lexists(directory):
        _attach(directory, bundle, cancel, progress)
        return
    staging, snapshot = _fetch(root, bundle, cancel, progress, cleanup)
    _publish_external(staging, directory, bundle, snapshot, cancel)


# @requirement REQ-ASR-004
def _install(
    directory: Path,
    bundle: InstallBundle,
    cancel: Event,
    progress: Progress | None,
    cleanup: ExitStack,
) -> None:
    if _default_status(bundle) != "available":
        try:
            snapshot = _verify(directory, bundle, cancel, progress, managed=True)
        except (Damaged, FileNotFoundError):
            pass
        else:
            if _default_status(bundle) != "downloaded":
                temp = cleanup.enter_context(TemporaryDirectory(dir=directory.parent))
                marker = Path(temp) / ".verified"
                marker.write_bytes(snapshot)
                marker.replace(directory / marker.name)
            return
    staging, snapshot = _fetch(directory.parent, bundle, cancel, progress, cleanup)
    try:
        (staging / ".verified").write_bytes(snapshot)
        _check(cancel)
        backup = _publish(staging, directory, bundle)
    except OSError as error:
        raise _disk_error(
            error, "Не удалось опубликовать проверенный комплект модели."
        ) from None
    if backup is not None:
        cleanup.callback(_staging.remove_pair, backup, bundle)


def _fetch(
    root: Path,
    bundle: InstallBundle,
    cancel: Event,
    progress: Progress | None,
    cleanup: ExitStack,
    source_directory: Path | None = None,
) -> tuple[Path, bytes]:
    if shutil.disk_usage(root).free < bundle.size_bytes:
        raise ModelError("Недостаточно места для комплекта модели.")
    staging = cleanup.enter_context(_staging.attempt(root, bundle))
    _process(staging, bundle, "download", cancel, progress, source_directory)
    return staging, _verify(staging, bundle, cancel, progress)
