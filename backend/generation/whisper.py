"""Исполнитель для отдельного процесса T32 с уже проверенными весами."""

import hashlib
import os
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, redirect_stdout
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, Protocol

from backend.contracts.generation import AudioSource, RawSegment, SpeechProgress
from backend.models.speech_catalog import WHISPER

SETTINGS: str = (
    f"{WHISPER.model.bundle_id}@{WHISPER.model.revision}:"
    "faster-whisper:v1:cuda:float16:ru:transcribe:vad=false"
)


def _check(stop: Event) -> None:
    if stop.is_set():
        raise InterruptedError("Распознавание Whisper остановлено.")


def _set_variable(stack: ExitStack, key: str, value: str) -> None:
    if key in os.environ:
        stack.callback(os.environ.__setitem__, key, os.environ[key])
    else:
        stack.callback(os.environ.pop, key, None)
    os.environ[key] = value


def _cuda_dlls(stack: ExitStack) -> None:
    if sys.platform == "win32":
        library = str(distribution("torch").locate_file("torch/lib"))
        _set_variable(stack, "PATH", library + os.pathsep + os.environ.get("PATH", ""))
        stack.enter_context(os.add_dll_directory(library))


class _TranscribeModule(Protocol):
    tokenizers: Any


@contextmanager
def _local_tokenizer(module: _TranscribeModule, directory: Path) -> Iterator[None]:
    # faster-whisper 1.2.1 при исчезновении файла вызывает from_pretrained
    # даже в offline-режиме. Ограничиваем только модуль конструктора в процессе
    # T32: files= перевёл бы и многогигабайтную модель CT2 на чтение из памяти.
    original = module.tokenizers
    spec = next(file for file in WHISPER.files if file.filename == "tokenizer.json")

    class LocalTokenizer:
        @staticmethod
        def from_file(filename: str) -> object:
            path = Path(filename)
            if path != directory / spec.filename or path.is_symlink():
                raise ValueError("Неверный путь Whisper: tokenizer.json")
            with path.open("rb") as stream:
                data = stream.read(spec.size_bytes + 1)
            if hashlib.sha256(data).hexdigest() != spec.sha256:
                raise ValueError("Не совпадает SHA-256 Whisper: tokenizer.json")
            return original.Tokenizer.from_buffer(data)

        @staticmethod
        def from_pretrained(name: str) -> object:
            raise ValueError("Недоступен файл Whisper: tokenizer.json")

    module.tokenizers = SimpleNamespace(Tokenizer=LocalTokenizer)
    try:
        yield
    finally:
        module.tokenizers = original


# @requirement REQ-GEN-002
# @requirement REQ-ASR-008
def transcribe(
    audio: AudioSource,
    paths: tuple[Path, ...],
    stop: Event,
    progress: SpeechProgress,
) -> tuple[RawSegment, ...]:
    _check(stop)
    if len(paths) != len(WHISPER.files):
        raise ValueError("Неполный комплект Whisper.")
    directory = paths[0].parent
    with redirect_stdout(sys.stderr), ExitStack() as stack:
        try:
            _set_variable(stack, "HF_HUB_OFFLINE", "1")
            _cuda_dlls(stack)
            whisper = import_module("faster_whisper")
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                f"Недоступны зависимости Whisper (speech): {exc}"
            ) from exc

        # Без tokenizer.json библиотека может вызвать from_pretrained даже
        # при local_files_only. Повторно проверяем наличие после импорта.
        for path, file in zip(paths, WHISPER.files, strict=True):
            if (
                path != directory / file.filename
                or path.is_symlink()
                or not path.is_file()
            ):
                raise ValueError(f"Недоступен файл Whisper: {file.filename}")
        _check(stop)
        with _local_tokenizer(whisper.transcribe, directory):
            model = whisper.WhisperModel(
                str(directory),
                device="cuda",
                compute_type="float16",
                local_files_only=True,
            )
        stack.callback(model.model.unload_model)
        _check(stop)

        # @requirement REQ-GEN-003
        segments, _ = model.transcribe(
            str(audio.path), language="ru", task="transcribe", vad_filter=False
        )
        result = []
        done = 0
        total = audio.duration_ms
        _check(stop)
        for segment in segments:
            _check(stop)
            end = round(segment.end * 1000)
            if text := segment.text.strip():
                result.append(RawSegment(round(segment.start * 1000), end, text))
            if done < end < total:
                done = end
                progress(done, total)
            _check(stop)
        _check(stop)
        progress(total, total)
        _check(stop)
        return tuple(result)
