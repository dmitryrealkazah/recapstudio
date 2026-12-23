from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from backend import models
from backend.contracts.generation import AudioSource, RawSegment
from backend.generation import transcription
from backend.generation.transcription import _key, _segments, transcribe
from backend.models.speech_catalog import GIGAAM, WHISPER
from backend.project import Draft, create_project


# @verifies REQ-GEN-013
# @verifies REQ-ASR-009
def test_transcript_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"first")
    key = _key(film, 1, WHISPER.model)
    assert _key(film, 1, WHISPER.model) == key
    assert _key(film, 2, WHISPER.model) != key
    assert _key(film, 1, GIGAAM.model) != key
    with monkeypatch.context() as change:
        change.setattr(transcription, "_VERSION", "changed")
        assert _key(film, 1, WHISPER.model) != key
    film.write_bytes(b"second")
    assert _key(film, 1, WHISPER.model) != key


# @verifies REQ-GEN-003
@pytest.mark.parametrize("offset", [-200, 300])
def test_film_time(offset: int) -> None:
    audio = AudioSource(Path("x"), offset, 900)
    assert _segments(audio, ()) == []
    assert _segments(audio, (RawSegment(600, 900, " Привет "),)) == [
        {
            "segmentId": "s1",
            "startMs": 600 + offset,
            "endMs": 900 + offset,
            "text": "Привет",
        }
    ]


# @verifies REQ-GEN-003
@pytest.mark.parametrize(
    "start,end", [(-1, 5), (0, 0), (2, 1), (0, 101), (True, 20), (1.2, 50)]
)
def test_invalid_interval(start: int, end: int) -> None:
    audio = AudioSource(Path("x"), 300, 100)
    with pytest.raises(ValueError, match="интервал"):
        _segments(audio, (RawSegment(start, end, "слово"),))
    with pytest.raises(ValueError, match="интервал"):
        _segments(audio, (RawSegment(0, 30, "а"), RawSegment(29, 40, "б")))


# @verifies REQ-ASR-008
def test_missing_weights_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    film = tmp_path / "film.mkv"
    film.touch()
    project = create_project(tmp_path, Draft("Тест", 15, film))
    with pytest.raises(models.ModelError, match="Скачайте"):
        transcribe(project, 1, WHISPER.model, Event(), lambda *_: None)
    monkeypatch.setattr(
        models,
        "verified_speech_paths",
        Mock(side_effect=models.Cancelled()),
    )
    with pytest.raises(InterruptedError):
        transcribe(project, 1, WHISPER.model, Event(), lambda *_: None)
    assert not (tmp_path / "cache").exists()
