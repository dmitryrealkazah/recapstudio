"""Подготовка, распознавание и чтение законченной расшифровки проекта."""

import json
import os
import sys
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import cast
from uuid import uuid4

from backend import models
from backend.cache.files import Files, project_lock
from backend.contracts import ModelVersion
from backend.contracts.generation import (
    Alignment,
    AudioSource,
    RawSegment,
    Segment,
    Transcript,
)
from backend.generation import alignment, recognizer, source
from backend.models.speech_catalog import ALIGNMENT, speech_bundle
from backend.project import ProjectFile

_VERSION = "pcm16-mono-16k-film-ms-v1"


def _check(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("Распознавание остановлено")


def _film_info(film: Path) -> tuple[os.stat_result, int]:
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        # st_ctime в Windows — время создания, а не изменения файла.
        class FileBasicInfo(ctypes.Structure):
            _fields_ = [
                ("CreationTime", ctypes.c_int64),
                ("LastAccessTime", ctypes.c_int64),
                ("LastWriteTime", ctypes.c_int64),
                ("ChangeTime", ctypes.c_int64),
                ("FileAttributes", wintypes.DWORD),
            ]

        query = ctypes.WinDLL(
            "kernel32", use_last_error=True
        ).GetFileInformationByHandleEx
        query.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        query.restype = wintypes.BOOL
        basic = FileBasicInfo()
        with film.open("rb") as stream:
            handle = msvcrt.get_osfhandle(stream.fileno())
            if not query(handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)):
                raise ctypes.WinError(ctypes.get_last_error())
            return os.fstat(stream.fileno()), basic.ChangeTime
    info = film.stat()
    return info, info.st_ctime_ns


# @requirement REQ-ASR-009
def _key(film: Path, stream: int, model: ModelVersion) -> str:
    if type(stream) is not int or stream < 0:
        raise ValueError("Неверный индекс звуковой дорожки")
    info, changed = _film_info(film)
    inputs = (
        _VERSION,
        str(film),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        changed,
        stream,
        model.bundle_id,
        model.revision,
        recognizer.executor(model).SETTINGS,
    )
    return "transcript-" + sha256(json.dumps(inputs).encode()).hexdigest()


# @requirement REQ-GEN-003
def _segments(audio: AudioSource, raw: tuple[RawSegment, ...]) -> list[Segment]:
    result: list[Segment] = []
    previous = 0
    for index, item in enumerate(raw, 1):
        start, end = item.start_ms, item.end_ms
        if (
            type(start) is not int
            or type(end) is not int
            or not previous <= start < end <= audio.duration_ms
        ):
            raise ValueError(f"Недопустимый интервал сегмента {index}")
        if not isinstance(item.text, str) or not item.text.strip():
            raise ValueError(f"Нет текста сегмента {index}")
        result.append(
            Segment(
                segmentId=f"s{index}",
                startMs=start + audio.offset_ms,
                endMs=end + audio.offset_ms,
                text=item.text.strip(),
            )
        )
        previous = end
    return result


def _read(
    files: Files, key: str, transcript_id: str | None
) -> dict[str, object] | None:
    data = files.get(key)
    if data is None:
        return None
    # Files проверил контрольную сумму вместе с именем (ключом входов).
    try:
        result: dict[str, object] = json.loads(data)
    except (ValueError, RecursionError):
        return None
    if not isinstance(result, dict) or not isinstance(result.get("transcriptId"), str):
        return None
    if transcript_id is not None and result["transcriptId"] != transcript_id:
        return None
    return result


# @requirement REQ-ASR-009
def _aligned_key(key: str, source_id: str) -> str:
    model = ALIGNMENT.model
    inputs = (key, source_id, model.bundle_id, model.revision, alignment.SETTINGS)
    return "transcript-" + sha256(json.dumps(inputs).encode()).hexdigest()


# @requirement REQ-GEN-013
def read_transcript(
    project: ProjectFile,
    stream_index: int,
    model: ModelVersion,
    transcript_id: str | None = None,
    *,
    source_id: str | None = None,
) -> dict[str, object] | None:
    film = project.draft.film
    if film is None or not film.is_file():
        return None
    try:
        speech_bundle(model)
    except ValueError:
        return None
    files = Files(project)
    files.index()
    key = _key(film, stream_index, model)
    result = _read(files, key, source_id)
    if (
        result is None
        or "alignment" in result
        or result.get("bundleId") != model.bundle_id
        or result.get("revision") != model.revision
        or result.get("streamIndex") != stream_index
        or key != _key(film, stream_index, model)
    ):
        return None
    # Без выбора и без точного ID возвращаем только исходную ASR, в том числе старую.
    current = str(result["transcriptId"])
    if source_id is None and transcript_id in (None, current):
        return result
    variant = _read(files, _aligned_key(key, current), transcript_id)
    if variant is None or variant["transcriptId"] == current:
        return None
    info = variant.get("alignment")
    if (
        not isinstance(info, dict)
        or info.get("sourceTranscriptId") != current
        or info.get("bundleId") != ALIGNMENT.model.bundle_id
        or info.get("revision") != ALIGNMENT.model.revision
        or info.get("settings") != alignment.SETTINGS
        or any(variant.get(k) != v for k, v in result.items() if k != "transcriptId")
        or key != _key(film, stream_index, model)
        or _read(files, key, current) != result
    ):
        return None
    return variant


def read_transcript_by_id(
    project: ProjectFile, transcript_id: str
) -> dict[str, object] | None:
    """Для generateDialogue известен только ID, не текущий выбор в интерфейсе."""
    files = Files(project)
    files.index()
    for key in files.keys("transcript"):
        result = _read(files, key, transcript_id)
        if result is None:
            continue
        stream = result.get("streamIndex")
        bundle = result.get("bundleId")
        revision = result.get("revision")
        if (
            type(stream) is int
            and isinstance(bundle, str)
            and isinstance(revision, str)
        ):
            return read_transcript(
                project, stream, ModelVersion(bundle, revision), transcript_id
            )
    return None


# @requirement REQ-ASR-008
def transcribe(
    project: ProjectFile,
    stream_index: int,
    model: ModelVersion,
    stop: Event,
    progress: Callable[[str, int, int], None],
    *,
    publish: Callable[[Path, Path], None] | None = None,
    source_id: str | None = None,
) -> str:
    _check(stop)
    film = project.draft.film
    if film is None:
        raise ValueError("Выберите MKV для распознавания")
    progress("verify", 0, 1)
    bundle = speech_bundle(model)
    key = _key(film, stream_index, model)
    if source_id is not None:
        return _align(
            project, film, stream_index, model, key, source_id, stop, progress, publish
        )
    try:
        paths = models.verified_speech_paths(model, stop)
    except models.Cancelled as exc:
        raise InterruptedError("Проверка модели остановлена") from exc
    progress("verify", 1, 1)
    _check(stop)
    progress("audio", 0, 1)
    with source.prepare(film, stream_index, stop) as audio:
        progress("audio", 1, 1)
        progress("transcribe", 0, audio.duration_ms)
        _check(stop)
        raw = recognizer.recognize(
            model,
            audio,
            paths,
            stop,
            lambda done, total: progress("transcribe", done, total),
        )
    _check(stop)
    # Пустой список — успешная проверка дорожки без распознанной речи.
    transcript_id = uuid4().hex
    result = Transcript(
        transcriptId=transcript_id,
        bundleId=model.bundle_id,
        revision=model.revision,
        title=bundle.title,
        streamIndex=stream_index,
        segments=_segments(audio, raw),
    )
    # @requirement REQ-GEN-015
    data = json.dumps(result, ensure_ascii=False).encode()
    # Как для отчётов: сначала блокировка проекта, затем IPC внутри publish.
    with project_lock(project):
        _check(stop)
        files = Files(project)
        files.index()
        if key != _key(film, stream_index, model):
            raise ValueError("Фильм изменился во время распознавания")
        files.put(key, data, stop=stop, publish=publish)
    return transcript_id


# @requirement REQ-ASR-012
# @requirement REQ-FACT-011
def _align(
    project: ProjectFile,
    film: Path,
    stream: int,
    model: ModelVersion,
    key: str,
    source_id: str,
    stop: Event,
    progress: Callable[[str, int, int], None],
    publish: Callable[[Path, Path], None] | None,
) -> str:
    original = read_transcript(project, stream, model)
    if original is None or original["transcriptId"] != source_id:
        raise ValueError("Исходная расшифровка недоступна или устарела")
    try:
        directory = models.verified_alignment_directory(stop)
        owner = directory.lstat()
        progress("verify", 1, 1)
        _check(stop)
        progress("audio", 0, 1)
        with source.prepare(film, stream, stop) as audio:
            progress("audio", 1, 1)
            _check(stop)
            with models.alignment_copy(directory, owner, stop) as private:
                progress("transcribe", 0, audio.duration_ms)
                _check(stop)
                rows = alignment.align(
                    audio,
                    cast(list[Segment], original["segments"]),
                    private,
                    stop,
                    lambda done, total: progress("transcribe", done, total),
                )
    except models.Cancelled as exc:
        raise InterruptedError("Проверка модели остановлена") from exc
    _check(stop)
    transcript_id = uuid4().hex
    info = Alignment(
        sourceTranscriptId=source_id,
        bundleId=ALIGNMENT.model.bundle_id,
        revision=ALIGNMENT.model.revision,
        settings=alignment.SETTINGS,
        segments=rows,
    )
    data = json.dumps(
        dict(original, transcriptId=transcript_id, alignment=info), ensure_ascii=False
    ).encode()
    # @requirement REQ-GEN-015
    with project_lock(project):
        _check(stop)
        files = Files(project)
        files.index()
        if key != _key(film, stream, model) or _read(files, key, source_id) != original:
            raise ValueError("Фильм или расшифровка изменились во время выравнивания")
        files.put(_aligned_key(key, source_id), data, stop=stop, publish=publish)
    return transcript_id
