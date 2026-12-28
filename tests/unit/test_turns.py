import hashlib
import subprocess
import wave
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.contracts.generation import Word
from backend.generation import community, turns
from backend.generation.speakers_audio import Vector


# @verifies REQ-FACT-011
# @verifies REQ-ASR-013
def test_word_requires_full_single_voice_in_mkv_time() -> None:
    word = Word(index=1, raw="Да!", normalized="да", startMs=1200, endMs=1300)
    turn = turns._Turn

    def match(*hits: turns._Turn) -> str:
        return turns._word(word, list(hits), 1000)["voice"]

    assert match(turn(0, 200, "B"), turn(200, 300, "A"), turn(300, 500, "B")) == "A"
    assert match(turn(190, 250, "A"), turn(250, 300, "A")) == "A"
    assert not match(turn(200, 299, "A"), turn(299, 300, "B"))
    assert not match(turn(0, 500, "A"), turn(220, 221, "B"))
    assert not match(turn(200, 250, "A"), turn(251, 300, "A"))
    assert not match(turn(201, 300, "A"))
    assert not match(turn(200, 299, "A"))
    del word["startMs"]
    assert not match(turn(0, 500, "A"))


# @verifies REQ-FACT-011
def test_silero_keeps_context_and_state_between_blocks() -> None:
    session = Mock()
    session.run.return_value = (np.ones(2), "h1", "c1")
    with patch.object(turns, "import_module") as module:
        module.return_value.get_vad_model.return_value.session = session
        detect = turns._continuous()
    pcm = np.arange(1024, dtype=np.float32)
    detect(pcm)
    detect(pcm + 1024)
    first, second = [call.args[1] for call in session.run.call_args_list]
    assert first["input"].shape == (2, 576)
    assert not first["input"][0, :64].any()
    np.testing.assert_array_equal(first["input"][1], pcm[448:])
    np.testing.assert_array_equal(second["input"][0, :64], pcm[-64:])
    assert (second["h"], second["c"]) == ("h1", "c1")


# @verifies REQ-FACT-011
def test_coverage_and_unknown_window_do_not_extend_another_voice() -> None:
    known = turns._Turn(0, 200, "a")
    sparse = turns._match(0, 1000, [known])
    assert not sparse.label and not sparse.short_speech and len(sparse.active_ms) == 10
    short = turns._Turn(0, 300, "", short=True)
    assert not turns._match(0, 140, [short]).short_speech
    assert turns._match(0, 160, [short]).short_speech
    unknown = turns._Turn(400, 900, "", 1)
    joined = turns._match(0, 900, [known, unknown])
    assert not joined.label and not joined.short_speech
    assert not turns._match(0, 900, []).active_ms


# @verifies REQ-FACT-011
def test_local_evidence_is_not_transferred_across_windows_or_changes() -> None:
    first = turns._Turn(0, 400, "", local=True)
    second = turns._Turn(440, 900, "", window=1, local=True)
    assert turns._match(0, 400, [first]).local_speech
    for rejected in (
        turns._match(0, 900, [first, second]),
        turns._match(0, 1000, [first]),
        turns._match(0, 100, [first]),
        turns._match(0, 400, [first, turns._Turn(200, 300, "a")]),
    ):
        assert not rejected.label and not rejected.short_speech
        assert not rejected.local_speech
    # Даже совпавшие глобальные метки не отменяют локальную смену.
    across = turns._match(
        0, 800, [turns._Turn(0, 400, "v1"), turns._Turn(400, 800, "v1", region=1)]
    )
    assert not across.label and not across.local_speech and "смена" in across.reason


# @verifies REQ-FACT-011
@pytest.mark.parametrize("missing", [True, False])
def test_unstable_full_profile_cannot_support_a_local_voice(missing: bool) -> None:
    samples = np.ones(64000)

    def embed(pcm: Vector) -> Vector | None:
        if pcm.size == samples.size:
            return None if missing else np.array([0.0, 1.0])
        return np.array([1.0, 0.0])

    (interval,) = turns._intervals(np.arange(200), samples, embed, Event())
    assert interval.profile is None and "Неустойчив" in interval.reason


# @verifies REQ-FACT-011
def test_smooth_bridge_between_incompatible_voices_is_not_local_evidence() -> None:
    # Соседние окна похожи, и даже профиль всего участка совместим с
    # обоими краями, но сами крайние опоры ортогональны.
    angles = np.repeat(np.linspace(0, np.pi / 2, 400), 320)

    def embed(pcm: Vector) -> Vector:
        angle = pcm.mean()
        return np.array([np.cos(angle), np.sin(angle)])

    (interval,) = turns._intervals(np.arange(400), angles, embed, Event())
    assert interval.profile is None and "Неустойчив" in interval.reason


# @verifies REQ-FACT-011
def test_ambiguous_edge_alone_does_not_trigger_short_probe_or_split() -> None:
    samples = np.arange(120 * 320, dtype=np.float64)
    widths: list[int] = []

    def embed(pcm: Vector) -> Vector:
        widths.append(pcm.size)
        if pcm.size == 600 * 16:
            return np.array([0.0, 1.0])
        if pcm[0] == 0 and pcm.size == 800 * 16:
            return np.array([0.5, np.sqrt(0.75)])
        return np.array([1.0, 0.0])

    (interval,) = turns._intervals(np.arange(120), samples, embed, Event())
    assert interval.profile is not None
    assert min(widths) == 800 * 16


# @verifies REQ-FACT-011
def test_cancel_inside_continuous_speech() -> None:
    stop = Event()

    def cancel(pcm: Vector) -> Vector:
        stop.set()
        return np.array([1.0, 0.0])

    with pytest.raises(InterruptedError):
        turns._intervals(np.arange(200), np.ones(64000), cancel, stop)


# @verifies REQ-FACT-011
def test_only_verified_files_are_loaded(tmp_path: Path) -> None:
    root = tmp_path / "source"
    root.mkdir()
    target = tmp_path / "copy"
    files = {
        "config.yaml": (3, hashlib.sha1(b"blob 3\0abc").hexdigest()),
        "model/bin": (3, hashlib.sha256(b"xyz").hexdigest()),
    }
    (root / "model").mkdir()
    (root / "model/bin").write_bytes(b"xyz")
    (root / "extra.py").write_bytes(b"")
    (root / "config.yaml").write_bytes(b"abc")
    with patch.object(community, "_FILES", files):
        community._snapshot(root, target, Event())
        assert not (target / "extra.py").exists()
        (root / "model/bin").write_bytes(b"bad")
        assert (target / "model/bin").read_bytes() == b"xyz"
        with pytest.raises(ValueError, match="model/bin"):
            community._snapshot(root, target, Event())
        (root / "config.yaml").write_bytes(b"bad")
        with pytest.raises(ValueError, match="config.yaml"):
            community._snapshot(root, target, Event())


# @verifies REQ-FACT-011
def test_community_offline_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop = Event()
    monkeypatch.setenv("RECAP_PYANNOTE", "not-local")
    with patch.object(subprocess, "Popen") as start:
        with pytest.raises(ValueError, match="RECAP_PYANNOTE"):
            community.intervals(tmp_path, stop)
        monkeypatch.setenv("RECAP_PYANNOTE", str(tmp_path))
        with pytest.raises(ValueError, match="config.yaml"):
            community.intervals(tmp_path, stop)
        start.assert_not_called()
        process = start.return_value.__enter__.return_value

        def cancel() -> None:
            stop.set()

        process.poll.side_effect = cancel
        monkeypatch.setenv("RECAP_PYANNOTE_PYTHON", str(tmp_path / "python"))
        (tmp_path / "python").touch()
        with patch.object(community, "_snapshot"), pytest.raises(InterruptedError):
            community.intervals(tmp_path, stop)
        assert start.call_args.args[0][:2] == [tmp_path / "python", "-I"]
        env = start.call_args.kwargs["env"]
        assert env["HF_HUB_OFFLINE"] == "1"
        assert env["PYANNOTE_METRICS_ENABLED"] == "0"
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        process.kill.assert_called_once()
        start.return_value.__exit__.assert_called_once()


# @verifies REQ-FACT-011
def test_community_waveform_and_nonexclusive_output(tmp_path: Path) -> None:
    path = tmp_path / "sound.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(np.array([-32768, 0, 16384], dtype="<i2").tobytes())
    torch, audio = Mock(), Mock()
    pipeline = audio.Pipeline.from_pretrained.return_value
    annotation = pipeline.return_value.speaker_diarization
    annotation.itertracks.return_value = [
        (SimpleNamespace(start=0, end=1), 0, "a"),
        (SimpleNamespace(start=0.25, end=0.60), 1, "b"),
    ]
    result = tmp_path / "result"
    with patch.object(community, "import_module", side_effect=[torch, audio]):
        community._infer(tmp_path, path, result)
    torch.device.assert_called_once_with("cpu")
    audio.Pipeline.from_pretrained.assert_called_once_with(tmp_path)
    tensor = torch.frombuffer.return_value.float.return_value
    tensor.div_.assert_called_once_with(32768)
    pipeline.assert_called_once_with(
        {
            "waveform": tensor.div_.return_value.unsqueeze.return_value,
            "sample_rate": 16000,
        }
    )
    assert result.read_text() == '[[0, 1000, "a"], [250, 600, "b"]]'
