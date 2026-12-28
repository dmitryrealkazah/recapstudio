import wave
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from backend import models
from backend.contracts.generation import AudioSource, RawSegment, Segment
from backend.generation import alignment, transcription
from backend.generation.transcription import _key, _segments, transcribe
from backend.models.speech_catalog import ALIGNMENT, GIGAAM, SPEECH_BUNDLES, WHISPER
from backend.project import Draft, create_project


# @verifies REQ-ASR-011
def test_alignment_manifest() -> None:
    assert ALIGNMENT in models.install_bundles() and ALIGNMENT not in SPEECH_BUNDLES
    assert ALIGNMENT.size_bytes == 1261967380 + 2250 + 256 + 96 + 1120 + 468
    assert [
        w.filename for w in ALIGNMENT.files if not w.filename.endswith(".json")
    ] == ["model.safetensors"]
    for file in ALIGNMENT.files:
        assert ALIGNMENT.url(file) == (
            "https://huggingface.co/internalhell/wav2vec2-large-ru-5ep/resolve/"
            "0595511b9ca3621f55f0fd5f8f4ef4c9edd0f07f/" + file.filename
        )


# @verifies REQ-ASR-012
def test_alignment_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    key = transcription._aligned_key("original", "one")
    assert key != transcription._aligned_key("original", "two")
    assert key != transcription._aligned_key("other", "one")
    with monkeypatch.context() as change:
        change.setattr(alignment, "SETTINGS", "changed")
        assert key != transcription._aligned_key("original", "one")
    monkeypatch.setattr(
        transcription,
        "ALIGNMENT",
        replace(ALIGNMENT, model=replace(ALIGNMENT.model, revision="next")),
    )
    assert key != transcription._aligned_key("original", "one")


# @verifies REQ-ASR-013
def test_normalization_and_blank() -> None:
    words = alignment._words("Ёж‑Ёж, ... 0 21 2034 9999 01 10000")
    assert [w["normalized"] for w in words] == [
        "ёж-ёж",
        "ноль",
        "двадцать один",
        "две тысячи тридцать четыре",
        "девять тысяч девятьсот девяносто девять",
        None,
        None,
    ]
    assert words[1]["index"] == 2
    lp = np.zeros((3, 2), dtype=np.float32)
    assert alignment._ctc(lp[:2], [1, 1]) is None
    assert alignment._ctc(lp, [1, 1]) == [(0, 1), (2, 3)]


# @verifies REQ-ASR-013
@pytest.mark.parametrize("offset", [-300, 200])
def test_alignment_positions(tmp_path: Path, offset: int) -> None:
    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(3200) + b"\x01\x00" * 16000)
    text = "А, ... а 21!"
    target = "а|а|двадцать|один"
    vocab = {c: i for i, c in enumerate(dict.fromkeys("_" + target))}
    frames = 49
    lp = np.full((frames, len(vocab)), -100, dtype=np.float32)
    lp[:, 0] = 0
    for i, c in enumerate(target):
        lp[2 * i + 1, vocab[c]] = 10
    emit = Mock(return_value=lp)
    start = offset + 100
    segment = Segment(segmentId="s1", startMs=start, endMs=start + 1000, text=text)
    with wave.open(str(path), "rb") as wav:
        row = alignment._phrase(wav, offset, segment, vocab, emit)
    emit.assert_called_once_with(b"\x01\x00" * 16000)
    assert "reason" not in row
    assert [
        (w["index"], w["raw"], w["startMs"] - start, w["endMs"] - start)
        for w in row["words"]
    ] == [
        (0, "А,", 20, 41),
        (2, "а", 102, 122),
        (3, "21!", 184, round(len(target) * 2000 / frames)),
    ]


# @verifies REQ-ASR-013
@pytest.mark.parametrize(
    "text,start,end,reason",
    [
        ("а", -1, 50, "outside"),
        ("а", 0, 101, "outside"),
        ("а", 0, 24, "short"),
        ("ааааа", 0, 100, "too-fast"),
        ("а X", 0, 100, "unsupported-word"),
        ("...", 0, 100, "empty"),
        ("аа", 0, 45, "no-ctc-path"),
    ],
)
def test_alignment_misses(
    tmp_path: Path, text: str, start: int, end: int, reason: str
) -> None:
    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(3200))
    with wave.open(str(path), "rb") as wav:
        row = alignment._phrase(
            wav,
            0,
            Segment(segmentId="s1", text=text, startMs=start, endMs=end),
            {"_": 0, "а": 1},
            Mock(return_value=np.zeros((2, 2), dtype=np.float32)),
        )
    assert row["reason"] == reason
    assert all("startMs" not in word and "endMs" not in word for word in row["words"])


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
