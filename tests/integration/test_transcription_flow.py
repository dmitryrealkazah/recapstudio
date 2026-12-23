import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Self
from unittest.mock import Mock

import pytest

from backend import models
from backend.cache import cache_size, clear_cache
from backend.cache.files import Files
from backend.contracts.generation import AudioSource, RawSegment
from backend.generation import recognizer, source, whisper
from backend.generation.transcription import (
    read_transcript,
    read_transcript_by_id,
    transcribe,
)
from backend.models import speech_catalog
from backend.models.speech_catalog import GIGAAM, WHISPER
from backend.project import Draft, ProjectFile, create_project, open_project


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ProjectFile:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    csv = tmp_path / "text.csv"
    csv.write_bytes(b"csv")
    monkeypatch.setattr(
        source,
        "prepare",
        Mock(
            return_value=nullcontext(AudioSource(tmp_path / "speech.wav", -200, 1000))
        ),
    )
    monkeypatch.setattr(models, "verified_speech_paths", Mock(return_value=(tmp_path,)))
    return create_project(tmp_path, Draft("Проект", 15, film, csv))


def _progress(stage: str, done: int, total: int) -> None:
    assert stage in {"verify", "audio", "transcribe"}
    assert 0 <= done <= total


# @verifies REQ-ASR-009
# @verifies REQ-GEN-003
def test_two_models(project: ProjectFile, monkeypatch: pytest.MonkeyPatch) -> None:
    recognize = Mock(return_value=(RawSegment(600, 900, "Речь"),))
    monkeypatch.setattr(recognizer, "recognize", recognize)
    for bundle in (WHISPER, GIGAAM):
        tid = transcribe(project, 2, bundle.model, Event(), _progress)
        assert recognize.call_args.args[0] == bundle.model
        assert read_transcript(project, 2, bundle.model, tid) == {
            "bundleId": bundle.model.bundle_id,
            "revision": bundle.model.revision,
            "transcriptId": tid,
            "streamIndex": 2,
            "title": bundle.title,
            "segments": [
                {"segmentId": "s1", "startMs": 400, "endMs": 700, "text": "Речь"}
            ],
        }
    reopened = open_project(project.path.parent)
    first = read_transcript(reopened, 2, WHISPER.model)
    assert first and first["transcriptId"] != tid
    assert read_transcript(reopened, 2, WHISPER.model, tid) is None
    assert recognize.call_count == 2
    recognize.return_value = ()
    new = transcribe(project, 2, GIGAAM.model, Event(), _progress)
    silent = read_transcript(project, 2, GIGAAM.model, new)
    assert silent and silent["segments"] == []
    assert read_transcript(project, 2, GIGAAM.model, tid) is None


# @verifies REQ-GEN-013
# @verifies REQ-ASR-009
def test_stale(project: ProjectFile, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        recognizer, "recognize", Mock(return_value=(RawSegment(300, 400, "да"),))
    )
    model = WHISPER.model
    tid = transcribe(project, 1, model, Event(), _progress)
    other = replace(model, revision="updated")
    with monkeypatch.context() as change:
        revised = replace(WHISPER, model=other)
        change.setattr(speech_catalog, "SPEECH_BUNDLES", (revised,))
        change.setattr(recognizer, "WHISPER", revised)
        assert read_transcript(project, 1, other) is None
    assert read_transcript(project, 2, model) is None
    with monkeypatch.context() as change:
        change.setattr(whisper, "SETTINGS", "new")
        assert read_transcript(project, 1, model) is None
    assert read_transcript(project, 1, model, tid)
    assert read_transcript_by_id(project, tid) == read_transcript(project, 1, model)
    film = project.draft.film
    assert film
    stamp = film.stat().st_mtime_ns
    replacement = film.with_suffix(".tmp")
    replacement.write_bytes(b"new!")
    os.utime(replacement, ns=(stamp, stamp))
    replacement.replace(film)
    assert read_transcript(project, 1, model, tid) is None
    assert read_transcript_by_id(project, tid) is None


# @verifies REQ-GEN-013
def test_rewrite_in_place(
    project: ProjectFile, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        recognizer, "recognize", Mock(return_value=(RawSegment(300, 400, "да"),))
    )
    film = project.draft.film
    assert film
    before = film.stat()
    tid = transcribe(project, 1, WHISPER.model, Event(), _progress)
    assert read_transcript(project, 1, WHISPER.model, tid)
    time.sleep(0.05)  # Разнести записи по разным тактам системных часов Windows.
    film.write_bytes(b"new!")
    os.utime(film, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = film.stat()
    assert after.st_ino == before.st_ino
    assert after.st_size == before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
    assert read_transcript(project, 1, WHISPER.model) is None
    assert read_transcript_by_id(project, tid) is None


# @verifies REQ-CACHE-008
# @verifies REQ-CACHE-009
def test_size_and_cleanup(
    project: ProjectFile, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recognizer, "recognize", Mock(return_value=()))
    transcribe(project, 2, GIGAAM.model, Event(), _progress)
    root = project.path.parent / "cache"
    (cached,) = root.iterdir()
    foreign = cached.with_name(cached.name.replace("-0.bin", "-1.bin"))
    foreign.write_bytes(b"not ours")
    assert cache_size(project).size_bytes == cached.stat().st_size > 0
    assert clear_cache(project).size_bytes == 0
    assert not cached.exists()
    assert foreign.read_bytes() == b"not ours"
    assert project.draft.film and project.draft.film.read_bytes() == b"film"


# @verifies REQ-GEN-015
def test_cancel_before_replace(
    project: ProjectFile, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recognizer, "recognize", Mock(return_value=()))
    tid = transcribe(project, 2, GIGAAM.model, Event(), _progress)
    original = project.path.read_bytes()
    stop = Event()
    put = Files.put

    def interrupt(
        files: Files, key: str, data: bytes, *, stop: Event, publish: None
    ) -> None:
        stop.set()
        put(files, key, data, stop=stop, publish=publish)

    monkeypatch.setattr(Files, "put", interrupt)
    with pytest.raises(InterruptedError, match="Запись"):
        transcribe(project, 2, GIGAAM.model, stop, _progress)
    assert read_transcript(project, 2, GIGAAM.model, tid)
    assert not list((project.path.parent / "cache").glob("*.tmp"))
    assert project.path.read_bytes() == original
    assert project.draft.csv and project.draft.csv.read_bytes() == b"csv"
    assert project.draft.film and project.draft.film.read_bytes() == b"film"


# @verifies REQ-GEN-015
def test_rejected_publication(
    project: ProjectFile, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(recognizer, "recognize", Mock(return_value=()))
    tid = transcribe(project, 2, GIGAAM.model, Event(), _progress)
    root = project.path.parent / "cache"
    (previous,) = root.iterdir()

    def reject(tmp: Path, path: Path) -> None:
        assert tmp.is_file() and tmp != path == previous
        raise InterruptedError("Публикация отменена")

    with pytest.raises(InterruptedError, match="Публикация"):
        transcribe(project, 2, GIGAAM.model, Event(), _progress, publish=reject)
    assert list(root.iterdir()) == [previous]
    assert read_transcript(project, 2, GIGAAM.model, tid)


# @verifies REQ-ASR-008
def test_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    processes: list[subprocess.Popen[bytes]] = []

    class TrackedProcess(subprocess.Popen[bytes]):
        def __enter__(self) -> Self:
            processes.append(self)
            return super().__enter__()

    monkeypatch.setattr(subprocess, "Popen", TrackedProcess)
    # Подменяем только тяжёлую библиотеку в окружении дочернего Python.
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    (tmp_path / "torch-1.dist-info").mkdir()
    (tmp_path / "torch/lib").mkdir(parents=True)
    (tmp_path / "faster_whisper.py").write_text("""
import json, os, sys, time
from types import SimpleNamespace
assert os.getenv("HF_HUB_OFFLINE") == "1"
os.write(1, b'not IPC')
transcribe = SimpleNamespace(tokenizers=None)
class WhisperModel:
    def __init__(self, path, **kwargs):
        self.directory = path
        self.model = SimpleNamespace(unload_model=lambda: None)
    def transcribe(self, path, **kwargs):
        def segments():
            if path == 'stop':
                with open(os.path.join(self.directory, 'worker.json'), 'w') as f:
                    json.dump([os.getpid(), sys.prefix, sys.executable], f)
            yield SimpleNamespace(start=0, end=0.1, text='ok')
            if path == 'stop':
                time.sleep(10)
                open(os.path.join(self.directory, 'not-cancelled'), 'w').close()
            if path == 'crash':
                os._exit(9)
            if path == 'fail':
                raise ValueError('bad input')
        return segments(), None
""")
    paths = tuple(tmp_path / file.filename for file in WHISPER.files)
    for path in paths:
        path.touch()

    def run(name: str) -> tuple[RawSegment, ...]:
        stop = Event()

        def progress(done: int, total: int) -> None:
            if name == "stop" and done == 100:
                # Получили запись из открытого progress именно этого исполнителя.
                process = processes[-1]
                assert process.poll() is None
                assert json.loads((tmp_path / "worker.json").read_bytes()) == [
                    process.pid,
                    sys.prefix,
                    sys.executable,
                ]
                stop.set()

        return recognizer.recognize(
            WHISPER.model, AudioSource(Path(name), -20, 500), paths, stop, progress
        )

    assert run("ok") == (RawSegment(0, 100, "ok"),)
    with pytest.raises(RuntimeError, match="bad input"):
        run("fail")
    with pytest.raises(RuntimeError, match="кодом 9"):
        run("crash")
    with pytest.raises(InterruptedError):
        run("stop")
    assert processes[-1].returncode is not None
    assert not (tmp_path / "not-cancelled").exists()
    assert "not IPC" not in capfd.readouterr().out
