import hashlib
import subprocess
import wave
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from backend.generation import community, turns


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
