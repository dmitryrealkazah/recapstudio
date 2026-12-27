from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend import models
from backend.generation import diarization as d
from backend.generation import speakers_wespeaker as we


# @verifies REQ-FACT-010
def test_noise_pause_and_short_speech_keep_original_lip_windows() -> None:
    noise = np.random.default_rng(42).normal(0, 1000, 16000)
    tone = 1000 * np.sin(2 * np.pi * 145 * np.arange(4800) / 16000)
    samples = np.r_[noise, np.zeros(8000), tone]
    vad = Mock(return_value=np.zeros(57, dtype=np.float32))
    embed = Mock()
    empty, _ = d._profile(samples, vad, embed)
    assert not empty.active_ms and not empty.label and empty.reason
    assert not empty.short_speech
    pcm = vad.call_args.args[0]
    assert pcm.dtype == np.float32 and len(pcm) == 57 * 512
    np.testing.assert_allclose(pcm[: len(samples)], samples / 32768)
    assert not pcm[len(samples) :].any()

    vad.return_value[32:] = 0.9
    short, _ = d._profile(samples, vad, embed)
    assert short.active_ms == frozenset(range(1500, 1800, 20))
    assert short.sounding(2520, 2680, 1000)
    assert not short.sounding(2100, 2280, 1000)
    assert short.reason and not short.label and short.short_speech
    brief, _ = d._profile(samples[:-3200], vad, embed)
    assert brief.active_ms and not brief.short_speech
    embed.assert_not_called()


# @verifies REQ-FACT-006
# @verifies REQ-FACT-010
def test_change_across_pause_is_not_averaged() -> None:
    sound = np.tile([-1000.0, 1000.0], 6400)
    samples = np.r_[sound, np.zeros(16000), sound]
    vad = Mock(return_value=np.ones(82, dtype=np.float32))
    embed = Mock(side_effect=np.eye(2))
    voice, vector = d._profile(samples, vad, embed)
    assert vector is None and not voice.label and "смена" in voice.reason
    assert not voice.short_speech
    assert 400 in voice.active_ms and 1200 not in voice.active_ms
    assert 2200 in voice.active_ms
    for call in embed.call_args_list:
        np.testing.assert_array_equal(call.args[0], sound)


# @verifies REQ-FACT-010
@pytest.mark.parametrize("ms", [300, 500])
def test_short_fragments_separated_by_pause_are_not_combined(ms: int) -> None:
    t = np.arange(ms * 16) / 16000
    samples = np.r_[
        1000 * np.sin(2 * np.pi * 145 * t),
        np.zeros(16000),
        1000 * np.sin(2 * np.pi * 235 * t),
    ]
    embed = Mock()
    voice, vector = d._profile(samples, Mock(return_value=np.ones(64)), embed)
    assert vector is None and not voice.label and not voice.short_speech
    assert "смена" in voice.reason
    embed.assert_not_called()


# @verifies REQ-FACT-010
@pytest.mark.parametrize("ms", [300, 1000])
def test_simultaneous_tones_block_profiles_and_short_speech(ms: int) -> None:
    t = np.arange(ms * 16) / 16000
    primary = 1000 * np.sin(2 * np.pi * 145 * t)
    vad = Mock(return_value=np.ones(32))
    embed = Mock(return_value=np.array([1.0, 0.0]))
    mixed = primary + 1000 * np.sin(2 * np.pi * 235 * t)
    voice, vector = d._profile(mixed, vad, embed)
    assert vector is None and not voice.label and not voice.short_speech
    assert "наложение" in voice.reason
    embed.assert_not_called()

    harmonic = primary + 1000 * np.sin(2 * np.pi * 290 * t)
    single, vector = d._profile(harmonic, vad, embed)
    assert single.short_speech == (ms == 300)
    assert (vector is not None) == (ms == 1000)


# @verifies REQ-FACT-010
def test_rejected_anchor_cannot_keep_weak_pair_together() -> None:
    b = np.array([1.0, 0, 0])
    a = np.array([0.6, 0.8, 0])
    c = np.array([0.6, 0.15, np.sqrt(0.6175)])
    rival = np.array([0.8, -0.36, -0.48])
    labels = d._labels([b, a, c, rival], Event())
    assert labels[:3] == ["", "", ""]


# @verifies REQ-FACT-010
def test_stop_during_final_group_scan() -> None:
    stop = Event()
    calls = 0

    def cancel(event: Event) -> None:
        nonlocal calls
        calls += 1
        # Два прохода по трём векторам, затем единственная группа.
        if calls == 7:
            stop.set()
            return
        we._check(event)

    with patch.object(d, "_check", side_effect=cancel), pytest.raises(InterruptedError):
        d._labels([np.array([1.0, 0.0])] * 3, stop)


# @verifies REQ-FACT-010
def test_ambiguous_bridge_does_not_merge_two_speakers() -> None:
    a, b = np.eye(2)
    bridge = (a + b) / np.sqrt(2)
    first, second, unknown, *rest = d._labels([a, b, bridge, b, a], Event())
    assert first and second and first != second and not unknown
    assert rest == [second, first]
    assert d._labels([a, a * 0.5 + b * np.sqrt(0.75)], Event()) == ["", ""]


# @verifies REQ-FACT-006
def test_verified_cpu_session_is_limited_and_stop_prevents_loading() -> None:
    stop = Event()
    ort = Mock()
    with (
        patch.object(
            models, "verified_comparison_path", return_value=Path("v.onnx")
        ) as verify,
        patch.object(we, "import_module", side_effect=[ort, Mock(), Mock()]),
    ):
        we.embedder(stop, limited=True)
        stop.set()
        with pytest.raises(InterruptedError):
            d.voices(Path("x"), Mock(), stop, Mock())
    verify.assert_called_once_with("wespeaker", stop)
    settings = ort.SessionOptions.return_value
    assert settings.intra_op_num_threads == 2 and settings.inter_op_num_threads == 1
    ort.InferenceSession.assert_called_once_with(
        "v.onnx", providers=["CPUExecutionProvider"], sess_options=settings
    )
