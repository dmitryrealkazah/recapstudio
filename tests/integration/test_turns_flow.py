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


def _tones(pcm: Vector) -> Vector:
    # Две ортогональные опоры. Смешанное окно даёт вектор, зависящий
    # от долей тонов, а не от порядка вызовов или позиции стыка.
    frames = pcm.reshape(-1, 320)
    power = np.abs(np.fft.rfft(frames))
    a = np.count_nonzero(power[:, 3] > power[:, 5])
    counts = np.array([a, len(frames) - a], dtype=np.float64)
    return counts / np.linalg.norm(counts)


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
        embed.return_value.side_effect = _tones
        result = turns.voices(path, 100, segments, "tracks", Event(), progress)
        vad.return_value.assert_called_once()
        for samples in (a, b):
            assert any(
                np.array_equal(call.args[0], samples.astype("<i2"))
                for call in embed.return_value.call_args_list
            )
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
def test_only_global_ambiguity_enables_local_lip_matching(tmp_path: Path) -> None:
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
        embed.return_value.side_effect = [None, None, vector, vector, vector]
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
    assert ambiguous.local_speech
    assert not missing.local_speech and not unstable.local_speech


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
            assert not voice.label and not voice.short_speech and not voice.local_speech
        assert embed.return_value.call_count == 2


# @verifies REQ-FACT-011
@pytest.mark.parametrize("cut", [940, 1760, 2540, 3320])
def test_change_off_grid_inside_continuous_speech(tmp_path: Path, cut: int) -> None:
    signal = np.r_[_tone(cut), _tone(4600 - cut, 250)]
    path = _wav(tmp_path / "edge.wav", signal)
    segments = [_segment(0, cut), _segment(cut, 4600), _segment(cut - 40, cut + 40)]
    with (
        patch.object(turns, "_continuous") as vad,
        patch.object(turns, "embedder") as embed,
    ):
        vad.return_value.return_value = np.ones(144, dtype=np.float32)
        embed.return_value.side_effect = _tones
        left, right, across = turns.voices(path, 0, segments, "tracks", Event(), Mock())
    assert left.label and right.label and left.label != right.label
    assert not across.label and not across.local_speech and not across.short_speech


# @verifies REQ-FACT-011
@pytest.mark.parametrize(
    "lead, middle, tail",
    [
        (2400, 760, 2440),
        (1420, 760, 2820),
        (1760, 600, 2640),
        (600, 1800, 0),
        (1800, 600, 0),
    ],
)
def test_short_turns_do_not_leak_into_the_adjacent_voice(
    tmp_path: Path, lead: int, middle: int, tail: int
) -> None:
    signal = np.r_[_tone(lead), _tone(middle, 250), _tone(tail)]
    path = _wav(tmp_path / "short-change.wav", signal)
    segments = [_segment(0, lead), _segment(lead, lead + middle)]
    cuts = [lead] if not tail else [lead, lead + middle]
    segments.extend(_segment(t - 100, t + 100) for t in cuts)
    segments.append(_segment(0, lead + middle + tail))
    with (
        patch.object(turns, "_continuous") as vad,
        patch.object(turns, "embedder") as embed,
    ):
        vad.return_value.return_value = np.ones(
            (len(signal) + 511) // 512, dtype=np.float32
        )
        embed.return_value.side_effect = _tones
        first, second, *across = turns.voices(
            path, 0, segments, "tracks", Event(), Mock()
        )
    for rejected in across:
        assert (
            not rejected.label
            and not rejected.local_speech
            and not rejected.short_speech
        )
    for voice, length in ((first, lead), (second, middle)):
        if length >= 800:
            assert voice.label
        else:
            assert voice.short_speech and not voice.label


# @verifies REQ-FACT-011
def test_local_mix_does_not_discard_surrounding_speech(tmp_path: Path) -> None:
    signal = _tone(6400)
    signal[48000:54400] += _tone(400, 230)
    path = _wav(tmp_path / "mix.wav", signal)
    segments = [_segment(0, 1400), _segment(3020, 3380), _segment(5000, 6400)]
    with (
        patch.object(turns, "_continuous") as vad,
        patch.object(turns, "embedder") as embed,
        patch.object(diarization, "_labels", return_value=["", ""]),
    ):
        vad.return_value.return_value = np.ones(200, dtype=np.float32)
        embed.return_value.return_value = np.array([1.0, 0.0])
        first, mixed, last = turns.voices(path, 0, segments, "tracks", Event(), Mock())
    assert first.local_speech and last.local_speech
    assert mixed.active_ms and not mixed.label
    assert not mixed.short_speech and not mixed.local_speech


# @verifies REQ-FACT-011
def test_variable_windows_use_whole_interval_for_repeated_voice(tmp_path: Path) -> None:
    speech = _tone(4800)
    path = _wav(tmp_path / "long.wav", np.r_[speech, np.zeros(4800), speech])
    segments = [_segment(0, 4800), _segment(5100, 9900)]
    # Сходство разных локальных окон 0.42: не сильная пара, но и не смена.
    # Полный профиль отличается от среднего двух локальных признаков.
    whole = np.array([1.0, 0.0, 0.0])
    variants = np.array(
        [[0.7, np.sqrt(0.29), np.sqrt(0.22)], [0.7, -np.sqrt(0.29), np.sqrt(0.22)]]
    )
    widths = []

    def variable(pcm: Vector) -> Vector:
        widths.append(len(pcm))
        return whole if len(pcm) == len(speech) else variants[len(widths) % 2]

    with (
        patch.object(turns, "_continuous") as vad,
        patch.object(turns, "embedder") as embed,
        patch.object(diarization, "_labels", wraps=diarization._labels) as labels,
    ):
        vad.return_value.return_value = np.ones(310, dtype=np.float32)
        embed.return_value.side_effect = variable
        first, second = turns.voices(path, 0, segments, "tracks", Event(), Mock())
    assert first.label and first.label == second.label
    assert widths.count(len(speech)) == 2 and 19200 in widths
    np.testing.assert_array_equal(labels.call_args.args[0], [whole, whole])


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
