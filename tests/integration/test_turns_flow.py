import wave
from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.contracts.generation import Segment
from backend.generation import community, diarization, turns
from backend.generation.speakers_audio import Vector


def _wav(path: Path, samples: Vector) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(samples.astype("<i2").tobytes())
    return path


def _segment(start: int, end: int) -> Segment:
    return Segment(segmentId=f"s{start}", startMs=start, endMs=end, text="Речь")


def _tone(ms: int, hz: int = 150) -> Vector:
    return 1000 * np.sin(2 * np.pi * hz * np.arange(ms * 16) / 16000)


# @verifies REQ-FACT-011
def test_full_audio_before_matching_short_unsorted_phrases(tmp_path: Path) -> None:
    a, b = _tone(800), _tone(800, 230)
    silence = np.zeros(4800)
    path = _wav(tmp_path / "test.wav", np.r_[a, b, a, silence, _tone(300)])
    segments = [
        _segment(1905, 2105),
        _segment(100, 900),
        _segment(900, 1700),
        _segment(850, 1050),
        _segment(2800, 3100),
        _segment(2510, 2770),
    ]
    before = deepcopy(segments)
    progress = Mock()
    with (
        patch.object(turns, "_continuous") as vad,
        patch.object(turns, "embedder") as embed,
    ):
        vad.return_value.return_value = np.ones(94, dtype=np.float32)
        embed.return_value.side_effect = np.eye(2)[[0, 0, 1, 1, 0, 0]]
        result = turns.voices(path, 100, segments, "tracks", Event(), progress)
        vad.return_value.assert_called_once()
        assert embed.return_value.call_count == 6
        for call, samples in zip(
            embed.return_value.call_args_list,
            [part for tone in (a, b, a) for part in (tone[:9600], tone[-9600:])],
            strict=True,
        ):
            np.testing.assert_array_equal(call.args[0], samples.astype("<i2"))
    assert segments == before and progress.call_count == len(segments)
    short, first, second, change, isolated, pause = result
    assert short.label == first.label != second.label
    assert first.label and second.label
    assert short.active_ms == frozenset(range(0, 200, 20))
    assert not change.label and not change.short_speech
    assert (
        not isolated.label and isolated.short_speech and len(isolated.active_ms) == 15
    )
    assert not pause.label and not pause.active_ms


# @verifies REQ-FACT-011
def test_rejected_profiles_do_not_enable_lip_matching(tmp_path: Path) -> None:
    signal = np.r_[
        _tone(800),
        np.zeros(4800),
        _tone(800),
        np.zeros(4800),
        _tone(120),
        np.zeros(640),
        _tone(120),
    ]
    path = _wav(tmp_path / "rejected.wav", signal)
    segments = [_segment(0, 800), _segment(1100, 1400), _segment(2200, 2480)]
    with (
        patch.object(turns, "_continuous") as vad,
        patch.object(turns, "embedder") as embed,
        patch.object(diarization, "_labels", return_value=[""]) as labels,
    ):
        vad.return_value.return_value = np.ones(78, dtype=np.float32)
        vector = np.array([1.0, 0.0])
        embed.return_value.side_effect = [None, None, vector, vector]
        missing, ambiguous, unstable = turns.voices(
            path, 0, segments, "tracks", Event(), Mock()
        )
        labels.assert_called_once()
        assert len(labels.call_args.args[0]) == 1
    for rejected in (missing, ambiguous, unstable):
        assert rejected.active_ms and not rejected.label and not rejected.short_speech
    assert "признаки" in missing.reason
    assert "Неоднозначное" in ambiguous.reason
    assert "устойчивой речи" in unstable.reason


# @verifies REQ-FACT-011
def test_change_without_pause_and_overlap_inside_windows(tmp_path: Path) -> None:
    path = _wav(tmp_path / "test.wav", np.r_[_tone(600), _tone(600, 230)])
    with (
        patch.object(turns, "_continuous") as vad,
        patch.object(turns, "embedder") as embed,
    ):
        vad.return_value.return_value = np.ones(38, dtype=np.float32)
        embed.return_value.side_effect = np.eye(2)
        for signal in (None, _tone(1200) + _tone(1200, 230)):
            if signal is not None:
                _wav(path, signal)
            (voice,) = turns.voices(
                path, 0, [_segment(0, 1200)], "tracks", Event(), Mock()
            )
            assert not voice.label and not voice.short_speech
        assert embed.return_value.call_count == 2


# @verifies REQ-FACT-011
def test_community_nested_turns_exact_edges_offset_and_cancel(tmp_path: Path) -> None:
    path = _wav(tmp_path / "speech.wav", _tone(3000))
    rows = [(2000, 3000, "c"), (0, 2000, "a"), (400, 900, "b")]
    segments = [
        _segment(0, 300),
        _segment(100, 301),
        _segment(800, 1900),
        _segment(1600, 2000),
        _segment(1900, 2900),
    ]
    stop = Event()
    progress = Mock()
    with patch.object(community, "intervals", return_value=rows) as infer:
        result = turns.voices(path, -100, segments, "community", stop, progress)
        infer.assert_called_once_with(path, stop)
        assert [v.label for v in result] == ["a", "", "a", "", "c"]
        assert all(not v.short_speech for v in result)
        assert progress.call_count == len(segments)
        with pytest.raises(ValueError, match="вне"):
            turns.voices(path, 1, segments, "community", stop, progress)
        infer.assert_called_once()
        cancel = Mock(side_effect=stop.set)
        with pytest.raises(InterruptedError):
            turns.voices(path, -100, segments, "community", stop, cancel)
        cancel.assert_called_once()
        with pytest.raises(InterruptedError):
            turns.voices(path, 0, segments, "tracks", stop, progress)
