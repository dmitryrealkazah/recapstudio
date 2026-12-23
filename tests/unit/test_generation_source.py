import subprocess
import sys
import wave
from pathlib import Path
from threading import Event

import pytest

from backend.generation import source
from backend.project.video import AudioTrack


# @verifies REQ-GEN-001
@pytest.mark.parametrize("index", [True, -1])
def test_invalid_index(tmp_path: Path, index: int) -> None:
    with (
        pytest.raises(ValueError, match="индекс"),
        source.prepare(tmp_path / "film.mkv", index, Event()),
    ):
        pytest.fail("Недопустимый индекс")


# @verifies REQ-GEN-003
def test_round_difference_only_after_converting_time_bases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def decode(command: list[str], stop: Event) -> subprocess.CompletedProcess[bytes]:
        (tmp_path / "video.pts").write_text("100049 1/100000\n")
        (tmp_path / "audio.pts").write_text("16010 1/16000\n17034 1/16000\n")
        with wave.open(command[-1], "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(32000))
        return subprocess.CompletedProcess(command, 0, b"", b"")

    monkeypatch.setattr(source, "_run", decode)
    audio = source._decode(tmp_path / "film.mkv", 1, tmp_path, Event())
    # 1000,625 − 1000,49 мс дают 0 мс, а не 1001 − 1000.
    assert audio.offset_ms == 0
    assert audio.duration_ms == 1000


def test_already_cancelled(tmp_path: Path) -> None:
    stop = Event()
    stop.set()
    with (
        pytest.raises(InterruptedError),
        source.prepare(tmp_path / "film.mkv", 1, stop),
    ):
        pytest.fail("Запуск после отмены")


# @verifies REQ-GEN-015
@pytest.mark.parametrize("stage", ["ffprobe", "ffmpeg"])
def test_cancel_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    film = tmp_path / "film.mkv"
    film.touch()
    existing = tmp_path / "film.wav"
    existing.write_bytes(b"original")
    if stage == "ffmpeg":
        monkeypatch.setattr(
            source, "audio_tracks", lambda _, *, stop: (AudioTrack(1, "", "", True),)
        )
    else:
        monkeypatch.setenv("RECAP_FFPROBE", "ffprobe")
    stop = Event()
    processes: list[subprocess.Popen[bytes]] = []
    outputs: list[Path] = []
    popen = subprocess.Popen

    def launch(command: list[str], **kwargs: int) -> subprocess.Popen[bytes]:
        if stage == "ffprobe":
            assert command[0] == "ffprobe" and command[-1] == str(film)
            assert "-select_streams" in command
        else:
            outputs.append(Path(command[-1]))
            outputs[0].write_bytes(b"partial")
        process = popen(
            [sys.executable, "-c", "import time; time.sleep(3)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        processes.append(process)
        stop.set()
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(InterruptedError), source.prepare(film, 1, stop):
        pytest.fail("Выдан неполный WAV")
    assert len(processes) == 1
    assert processes[0].returncode not in (None, 0)
    if stage == "ffmpeg":
        assert not outputs[0].parent.exists()
    assert existing.read_bytes() == b"original"
