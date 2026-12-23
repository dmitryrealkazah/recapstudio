"""Один процесс на запуск модели. Каналы приложения не участвуют в обмене."""

import json
import os
import subprocess
import sys
from dataclasses import astuple
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType

from backend.contracts import ModelVersion
from backend.contracts.generation import AudioSource, RawSegment, SpeechProgress
from backend.generation import gigaam, whisper
from backend.models.speech_catalog import GIGAAM, WHISPER


def executor(model: ModelVersion) -> ModuleType:
    if model == WHISPER.model:
        return whisper
    if model == GIGAAM.model:
        return gigaam
    raise ValueError("Нет исполнителя для выбранной модели")


def _main(
    root: Path,
    bundle: str,
    revision: str,
    wav: str,
    offset: str,
    duration: str,
    *paths: str,
) -> None:
    audio = AudioSource(Path(wav), int(offset), int(duration))
    try:
        with (root / "progress").open("ab") as log:

            def progress(current: int, total: int) -> None:
                log.write(f"{current} {total}\n".encode())
                log.flush()

            segments = executor(ModelVersion(bundle, revision)).transcribe(
                audio, tuple(map(Path, paths)), Event(), progress
            )
        result = json.dumps([astuple(item) for item in segments])
    except Exception as exc:
        (root / "error").write_text(f"{type(exc).__name__}: {exc}", encoding="utf-8")
        raise
    (root / "result").write_text(result, encoding="ascii")


# @requirement REQ-ASR-008
def recognize(
    model: ModelVersion,
    audio: AudioSource,
    paths: tuple[Path, ...],
    stop: Event,
    progress: SpeechProgress,
) -> tuple[RawSegment, ...]:
    # Не ждём EOF канала: даже авария нативного кода или унаследованный
    # библиотекой дескриптор не мешают дождаться самого процесса.
    with TemporaryDirectory(prefix="recap-asr-") as directory:
        root = Path(directory)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        executable = sys.executable
        if sys.platform == "win32":
            # Как в multiprocessing CPython: сохраняем venv, но запускаем
            # сам интерпретатор, а не launcher, который не владеет progress.
            executable = getattr(sys, "_base_executable", sys.executable)
            env["__PYVENV_LAUNCHER__"] = sys.executable
        command = [
            executable,
            "-m",
            "backend.generation.recognizer",
            directory,
            model.bundle_id,
            model.revision,
            str(audio.path),
            str(audio.offset_ms),
            str(audio.duration_ms),
            *map(str, paths),
        ]
        with (
            (root / "progress").open("w+b") as log,
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                env=env,
            ) as process,
        ):
            try:
                while True:
                    finished = process.poll() is not None
                    while not stop.is_set():
                        position = log.tell()
                        line = log.readline()
                        if not line.endswith(b"\n"):
                            log.seek(position)
                            break
                        current, total = map(int, line.split())
                        progress(current, total)
                    if stop.is_set():
                        raise InterruptedError("Распознавание остановлено")
                    if finished:
                        break
                    stop.wait(0.1)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if (root / "error").exists():
            raise RuntimeError((root / "error").read_text(encoding="utf-8"))
        if process.returncode:
            raise RuntimeError(
                f"Процесс распознавания завершился с кодом {process.returncode}"
            )
        data = json.loads((root / "result").read_bytes())
        return tuple(RawSegment(*item) for item in data)


if __name__ == "__main__":
    _main(Path(sys.argv[1]), *sys.argv[2:])
