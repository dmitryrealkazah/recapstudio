import os
import sys
from collections.abc import Iterator
from contextlib import ExitStack, nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import AudioSource, RawSegment
from backend.generation import whisper
from backend.models.speech_catalog import WHISPER


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, ...]:
    monkeypatch.setattr(whisper, "_cuda_dlls", Mock())
    paths = tuple(tmp_path / file.filename for file in WHISPER.files)
    for path in paths:
        path.touch()
    return paths


def test_windows_library_search(tmp_path: Path) -> None:
    library = tmp_path / "torch/lib"
    original = os.environ.get("PATH")
    with (
        patch.object(sys, "platform", "win32"),
        patch.object(whisper, "distribution") as distribution,
        patch.object(os, "add_dll_directory", create=True) as add,
    ):
        distribution.return_value.locate_file.return_value = library
        add.return_value = nullcontext()
        with ExitStack() as stack:
            whisper._cuda_dlls(stack)
            distribution.assert_called_once_with("torch")
            distribution.return_value.locate_file.assert_called_once_with("torch/lib")
            add.assert_called_once_with(str(library))
            assert os.environ["PATH"].split(os.pathsep)[0] == str(library)
    assert os.environ.get("PATH") == original


# @verifies REQ-ASR-008
def test_no_extra(paths: tuple[Path, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    audio = AudioSource(Path("speech.wav"), 0, 1000)
    with pytest.raises(RuntimeError, match="speech.*faster_whisper"):
        whisper.transcribe(audio, paths, Event(), Mock())


# @verifies REQ-GEN-002
# @verifies REQ-ASR-008
def test_no_cpu_retry(paths: tuple[Path, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    api = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", api)
    api.WhisperModel.side_effect = RuntimeError("CUDA unavailable")
    with pytest.raises(RuntimeError, match="CUDA"):
        whisper.transcribe(AudioSource(Path("a.wav"), 0, 1000), paths, Event(), Mock())
    api.WhisperModel.assert_called_once_with(
        str(paths[0].parent),
        device="cuda",
        compute_type="float16",
        local_files_only=True,
    )


# @verifies REQ-GEN-003
def test_wav_times_ignore_offset_and_blank_segments(
    paths: tuple[Path, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    api = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", api)
    recognize = api.WhisperModel.return_value.transcribe
    recognize.return_value = (
        iter(
            [
                SimpleNamespace(start=0, end=0.1, text=" "),
                SimpleNamespace(start=0.150, end=1.0, text=" Да. "),
            ]
        ),
        None,
    )
    audio = AudioSource(Path("a.wav"), -240, 1000)
    assert whisper.transcribe(audio, paths, Event(), Mock()) == (
        RawSegment(150, 1000, "Да."),
    )
    recognize.assert_called_once_with(
        str(audio.path), language="ru", task="transcribe", vad_filter=False
    )


# @verifies REQ-ASR-008
@pytest.mark.parametrize("cancel", [True, False])
def test_partial_result_not_returned(
    paths: tuple[Path, ...], monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    stop = Event()
    api = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", api)
    model = api.WhisperModel.return_value

    def segments() -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(start=0, end=0.5, text="Пока")
        raise RuntimeError("CUDA segment")

    model.transcribe.return_value = (segments(), None)
    progress = Mock()
    if cancel:
        progress.side_effect = lambda *_: stop.set()
    with pytest.raises(InterruptedError if cancel else RuntimeError):
        whisper.transcribe(AudioSource(Path("a.wav"), 0, 1000), paths, stop, progress)
    progress.assert_called_once_with(500, 1000)
    model.model.unload_model.assert_called_once_with()
    api.WhisperModel.assert_called_once()
