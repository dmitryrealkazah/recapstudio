import json
import os
import shutil
import subprocess
import sys
import time
import wave
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import Self
from unittest.mock import Mock

import pytest

from backend import models
from backend.cache import cache_size, clear_cache
from backend.cache.files import Files
from backend.contracts.generation import AudioSource, RawSegment, Segment
from backend.generation import alignment, recognizer, source, whisper
from backend.generation.transcription import (
    _film_info,
    read_transcript,
    read_transcript_by_id,
    transcribe,
)
from backend.ipc import transcription_commands as commands
from backend.models import speech_catalog
from backend.models.speech_catalog import ALIGNMENT, GIGAAM, WHISPER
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


@pytest.fixture
def ready(project: ProjectFile, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    # Запись до T120: новый производитель не должен замаскировать смену старого ключа.
    film = project.draft.film
    assert film
    info, changed = _film_info(film)
    inputs = (
        "pcm16-mono-16k-film-ms-v1",
        str(film),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        changed,
        1,
        WHISPER.model.bundle_id,
        WHISPER.model.revision,
        whisper.SETTINGS,
    )
    tid = "aa" * 16
    original = {
        "bundleId": WHISPER.model.bundle_id,
        "revision": WHISPER.model.revision,
        "streamIndex": 1,
        "title": WHISPER.title,
        "transcriptId": tid,
        "segments": [
            {"segmentId": "s1", "startMs": -100, "endMs": -55, "text": "А!"},
            {"segmentId": "s2", "startMs": 0, "endMs": 45, "text": "три"},
            {"segmentId": "s3", "startMs": 100, "endMs": 145, "text": "а"},
        ],
    }
    key = "transcript-" + sha256(json.dumps(inputs).encode()).hexdigest()
    Files(project).put(key, json.dumps(original, ensure_ascii=False).encode())
    monkeypatch.setattr(recognizer, "recognize", Mock(side_effect=AssertionError))
    monkeypatch.setattr(
        models, "verified_speech_paths", Mock(side_effect=AssertionError)
    )
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    with wave.open(str(tmp_path / "speech.wav"), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(32000))
    # Настоящий дочерний процесс и CTC, вместо CUDA — два кадра на 45 мс.
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    vocab = {
        c: i for i, c in enumerate(["<pad>", "а", "т", "р", "и", *map(str, range(34))])
    }
    folder = tmp_path / "connected"
    folder.mkdir()
    files = []
    for file in ALIGNMENT.files:
        data = (
            json.dumps(vocab).encode()
            if file.filename == "vocab.json"
            else file.filename.encode()
        )
        (folder / file.filename).write_bytes(data)
        files.append(
            replace(file, size_bytes=len(data), sha256=sha256(data).hexdigest())
        )
    monkeypatch.setattr(models, "ALIGNMENT", replace(ALIGNMENT, files=tuple(files)))
    models.download(ALIGNMENT.model, Event(), existing=folder)
    (tmp_path / "torch.py").write_text("""
from contextlib import nullcontext as inference_mode
from types import SimpleNamespace
cuda = SimpleNamespace(is_available=lambda: True)
""")
    (tmp_path / "transformers.py").write_text("""
import os, json, numpy as np, time
from types import SimpleNamespace
assert os.getenv('HF_HUB_OFFLINE') == os.getenv('TRANSFORMERS_OFFLINE') == '1'
class Wav2Vec2Processor:
    @classmethod
    def from_pretrained(cls, path, *, local_files_only):
        assert local_files_only
        vocab = json.loads((path/'vocab.json').read_bytes())
        return SimpleNamespace(tokenizer=SimpleNamespace(get_vocab=lambda: vocab),
            feature_extractor=lambda x, **kw: SimpleNamespace(input_values=SimpleNamespace(cuda=lambda: x)))
class Wav2Vec2ForCTC:
    config = SimpleNamespace(pad_token_id=0,vocab_size=39)
    calls = 0
    @classmethod
    def from_pretrained(cls,path,*,local_files_only,use_safetensors):
        assert local_files_only and use_safetensors
        return cls()
    def eval(self): return self
    def cuda(self): return self
    def __call__(self,x):
        assert len(x)==720
        self.calls += 1
        if self.calls == 2:
            if os.getenv('CTC_TEST')=='fail': raise RuntimeError('bad emission')
            if os.getenv('CTC_TEST')=='wait': time.sleep(10)
        return SimpleNamespace(logits=self)
    def log_softmax(self, dim): return [self]
    def cpu(self): return self
    def numpy(self): return np.array([[-2,0]+[-3]*37,[0,-2]+[-3]*37],dtype='float32')
""")
    return tid


# @verifies REQ-ASR-004
# @verifies REQ-ASR-012
@pytest.mark.parametrize("change", ["config", "directory", "binding", "cancel"])
def test_model_replaced_during_prepare(
    project: ProjectFile,
    ready: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    model = WHISPER.model
    tid = transcribe(project, 1, model, Event(), _progress, source_id=ready)
    root = project.path.parent / "cache"
    saved = {path: path.read_bytes() for path in root.iterdir()}
    folder = tmp_path / "connected"
    other = tmp_path / "other"
    stop = Event()

    def prepare(film: Path, stream: int, stop: Event) -> nullcontext[AudioSource]:
        if change == "config":
            config = folder / "preprocessor_config.json"
            original = config.stat()
            config.write_bytes(b"x" * original.st_size)
            os.utime(config, ns=(original.st_atime_ns, original.st_mtime_ns))
        elif change == "directory":
            folder.rename(other)
            shutil.copytree(other, folder)
        elif change == "binding":
            shutil.copytree(folder, other)
            models.download(ALIGNMENT.model, Event(), existing=other)
        else:
            stop.set()
        return nullcontext(AudioSource(tmp_path / "speech.wav", -200, 1000))

    monkeypatch.setattr(source, "prepare", prepare)
    monkeypatch.setattr(alignment, "align", Mock(side_effect=AssertionError))
    with pytest.raises(InterruptedError if change == "cancel" else models.Damaged):
        transcribe(project, 1, model, stop, _progress, source_id=ready)
    assert {path: path.read_bytes() for path in root.iterdir()} == saved
    assert read_transcript_by_id(project, tid)
    assert read_transcript_by_id(project, ready)


# @verifies REQ-ASR-004
def test_private_alignment_copy(ready: str) -> None:
    folder = models.verified_alignment_directory(Event())
    with (
        pytest.raises(models.Damaged, match="изменился"),
        models.alignment_copy(folder, folder.lstat(), Event()) as private,
    ):
        assert private != folder
        config = "preprocessor_config.json"
        original = (folder / config).stat()
        (folder / config).write_bytes(b"x" * original.st_size)
        os.utime(
            folder / config, ns=(original.st_atime_ns, original.st_mtime_ns - 10**9)
        )
        assert (private / config).read_bytes() == config.encode()
    assert not private.exists()


# @verifies REQ-ASR-013
def test_outside_progress(ready: str, tmp_path: Path) -> None:
    audio = AudioSource(tmp_path / "speech.wav", 200, 1000)
    segments = [
        Segment(segmentId="s1", startMs=50, endMs=150, text="а"),
        Segment(segmentId="s2", startMs=1250, endMs=1300, text="а"),
    ]
    updates: list[tuple[int, int]] = []
    rows = alignment.align(
        audio,
        segments,
        models.verified_alignment_directory(Event()),
        Event(),
        lambda done, total: updates.append((done, total)),
    )
    assert updates == [(0, 1000), (1000, 1000)]
    assert [row["reason"] for row in rows] == ["outside", "outside"]
    assert [(s["startMs"], s["endMs"]) for s in segments] == [(50, 150), (1250, 1300)]
    assert all(
        "startMs" not in row["words"][0] and "endMs" not in row["words"][0]
        for row in rows
    )


# @verifies REQ-ASR-013
# @verifies REQ-FACT-011
def test_ready_variant(
    project: ProjectFile, ready: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(commands.Selection, "check_track", Mock())
    model = WHISPER.model
    fields: dict[str, object] = {
        "streamIndex": 1,
        "bundleId": model.bundle_id,
        "revision": model.revision,
    }
    params = {
        "sourceTranscriptId": ready,
        "bundleId": ALIGNMENT.model.bundle_id,
        "revision": ALIGNMENT.model.revision,
    }
    with pytest.raises(commands.InvalidModel):
        commands.selection(
            project, None, dict(fields, alignment=dict(params, revision="wrong")), False
        )
    choice = commands.selection(project, None, dict(fields, alignment=params), False)
    original = read_transcript_by_id(project, ready)
    assert original and "alignment" not in original
    assert commands.read(choice, Event()) is None

    def publish(tmp: Path, path: Path) -> None:
        tmp.replace(path)

    result = commands.run(choice, "align", Event(), lambda _: None, publish)
    assert result["event"] == "transcribed", result
    tid = result["transcriptId"]
    assert tid != ready
    monkeypatch.setattr(
        models, "verified_alignment_directory", Mock(side_effect=AssertionError)
    )
    project = open_project(project.path.parent)
    variant = read_transcript_by_id(project, tid)
    assert variant and variant == commands.read(choice, Event())
    assert read_transcript(project, 1, model, tid) == variant
    assert (
        read_transcript(project, 1, model)
        == original
        == read_transcript_by_id(project, ready)
    )
    assert variant["segments"] == original["segments"]
    info = variant["alignment"]
    assert isinstance(info, dict)
    assert info == dict(params, settings=alignment.SETTINGS, segments=info["segments"])
    first, miss, last = info["segments"]
    assert first == {
        "segmentId": "s1",
        "words": [
            {"index": 0, "raw": "А!", "normalized": "а", "startMs": -100, "endMs": -78}
        ],
    }
    assert miss == {
        "segmentId": "s2",
        "reason": "too-fast",
        "words": [{"index": 0, "raw": "три", "normalized": "три"}],
    }
    assert last["words"][0]["startMs"] == 100
    with monkeypatch.context() as change:
        change.setattr(alignment, "SETTINGS", "changed")
        assert read_transcript_by_id(project, tid) is None
    assert read_transcript(project, 1, model, source_id=tid) is None
    assert read_transcript(project, 1, model, ready, source_id=ready) is None


# @verifies REQ-ASR-009
# @verifies REQ-ASR-012
def test_replaced_source(
    project: ProjectFile, ready: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = WHISPER.model
    variant = transcribe(project, 1, model, Event(), _progress, source_id=ready)
    old = read_transcript_by_id(project, ready)
    assert old
    monkeypatch.setattr(models, "verified_speech_paths", Mock(return_value=()))
    monkeypatch.setattr(
        recognizer,
        "recognize",
        Mock(
            return_value=(
                RawSegment(100, 145, "А!"),
                RawSegment(200, 245, "три"),
                RawSegment(300, 345, "а"),
            )
        ),
    )

    def replace_source(stage: str, done: int, total: int) -> None:
        if stage == "transcribe" and done == 345:
            transcribe(project, 1, model, Event(), _progress)

    with pytest.raises(ValueError, match="изменились"):
        transcribe(project, 1, model, Event(), replace_source, source_id=ready)
    new = read_transcript(project, 1, model)
    assert new and new["segments"] == old["segments"] and new["transcriptId"] != ready
    assert read_transcript_by_id(project, variant) is None
    assert (
        read_transcript(project, 1, model, source_id=str(new["transcriptId"])) is None
    )
    with pytest.raises(ValueError, match="устарела"):
        transcribe(project, 1, model, Event(), _progress, source_id=ready)


# @verifies REQ-GEN-015
# @verifies REQ-GEN-002
def test_unfinished_alignment(
    project: ProjectFile, ready: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = WHISPER.model
    original = read_transcript_by_id(project, ready)
    with monkeypatch.context() as change:
        change.setattr(
            models,
            "verified_alignment_directory",
            Mock(side_effect=models.Damaged("Неполный комплект")),
        )
        with pytest.raises(models.Damaged):
            transcribe(project, 1, model, Event(), _progress, source_id=ready)
    assert read_transcript(project, 1, model, source_id=ready) is None
    tid = transcribe(project, 1, model, Event(), _progress, source_id=ready)
    root = project.path.parent / "cache"
    saved = {p: p.read_bytes() for p in root.iterdir()}
    monkeypatch.setenv("CTC_TEST", "fail")
    with pytest.raises(RuntimeError, match="bad emission"):
        transcribe(project, 1, model, Event(), _progress, source_id=ready)
    stop = Event()

    def cancel(stage: str, done: int, total: int) -> None:
        if stage == "transcribe" and done == 145:
            stop.set()

    monkeypatch.setenv("CTC_TEST", "wait")
    with pytest.raises(InterruptedError):
        transcribe(project, 1, model, stop, cancel, source_id=ready)
    assert {p: p.read_bytes() for p in root.iterdir()} == saved
    assert read_transcript_by_id(project, tid)
    assert read_transcript_by_id(project, ready) == original
    for path, data in saved.items():
        if tid.encode() in data:
            path.write_bytes(data[:-1])
    assert read_transcript_by_id(project, tid) is None
    assert read_transcript_by_id(project, ready) == original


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
