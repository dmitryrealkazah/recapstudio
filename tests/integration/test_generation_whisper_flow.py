import hashlib
import os
import socket
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from backend import models
from backend.contracts.generation import AudioSource, RawSegment
from backend.generation import whisper
from backend.models.speech_catalog import WHISPER


@pytest.fixture
def verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, ...]:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(socket.socket, "connect", Mock(side_effect=AssertionError))
    monkeypatch.setattr(whisper, "_cuda_dlls", Mock())
    files = tuple(
        replace(file, size_bytes=1, sha256=hashlib.sha256(b"x").hexdigest())
        for file in WHISPER.files
    )
    bundle = replace(WHISPER, files=files)
    monkeypatch.setattr(whisper, "WHISPER", bundle)
    monkeypatch.setattr(models, "SPEECH_BUNDLES", (bundle,))
    directory = models._directory(bundle)
    directory.mkdir(parents=True)
    for file in files:
        (directory / file.filename).write_bytes(b"x")
    return models.verified_speech_paths(bundle.model)


# @verifies REQ-ASR-008
def test_lost_tokenizer(
    verified: tuple[Path, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    api = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", api)
    (verified[0].parent / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="tokenizer.json"):
        whisper.transcribe(
            AudioSource(Path("a.wav"), 0, 1000), verified, Event(), Mock()
        )
    api.WhisperModel.assert_not_called()


# @verifies REQ-ASR-008
@pytest.mark.parametrize("change", ["delete", "replace", "keep"])
def test_tokenizer_during_construction(
    verified: tuple[Path, ...], monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    api = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", api)
    original = api.transcribe.tokenizers
    model = Mock()
    model.transcribe.return_value = (iter(()), None)

    def construct(directory: str, **kwargs: object) -> Mock:
        assert "files" not in kwargs
        path = Path(directory) / "tokenizer.json"
        if change == "delete":
            path.unlink()
        elif change == "replace":
            path.write_bytes(b"y")
        # Ветви WhisperModel.__init__ 1.2.1 после загрузки CTranslate2.
        tokenizer = api.transcribe.tokenizers.Tokenizer
        if path.is_file():
            model.hf_tokenizer = tokenizer.from_file(str(path))
        else:
            model.hf_tokenizer = tokenizer.from_pretrained("openai/whisper-tiny")
        return model

    api.WhisperModel.side_effect = construct
    audio = AudioSource(Path("a.wav"), 0, 1000)
    if change == "keep":
        assert whisper.transcribe(audio, verified, Event(), Mock()) == ()
        original.Tokenizer.from_buffer.assert_called_once_with(b"x")
    else:
        with pytest.raises(ValueError, match="tokenizer.json"):
            whisper.transcribe(audio, verified, Event(), Mock())
        original.Tokenizer.from_buffer.assert_not_called()
        model.transcribe.assert_not_called()
    api.WhisperModel.assert_called_once()
    original.Tokenizer.from_pretrained.assert_not_called()
    assert api.transcribe.tokenizers is original


# @verifies REQ-GEN-002
# @verifies REQ-GEN-003
def test_local_russian_segments(
    verified: tuple[Path, ...],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    audio = AudioSource(Path("дорожка.wav"), 800, 2000)
    api = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", api)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    model = api.WhisperModel.return_value

    def recognize(
        *args: object, **kwargs: object
    ) -> tuple[list[SimpleNamespace], None]:
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        print("diagnostic")
        return [
            SimpleNamespace(start=0.012, end=0.3339, text="Привет!"),
            SimpleNamespace(start=0.510, end=1.5, text=" Как дела?"),
        ], None

    model.transcribe.side_effect = recognize
    progress = Mock()
    result = whisper.transcribe(audio, verified, Event(), progress)
    assert result == (
        RawSegment(12, 334, "Привет!"),
        RawSegment(510, 1500, "Как дела?"),
    )
    assert progress.call_args_list == [
        call(334, 2000),
        call(1500, 2000),
        call(2000, 2000),
    ]
    api.WhisperModel.assert_called_once_with(
        str(verified[0].parent),
        device="cuda",
        compute_type="float16",
        local_files_only=True,
    )
    model.transcribe.assert_called_once_with(
        str(audio.path), language="ru", task="transcribe", vad_filter=False
    )
    model.model.unload_model.assert_called_once_with()
    assert os.environ["HF_HUB_OFFLINE"] == "0"
    assert capsys.readouterr().out == ""
