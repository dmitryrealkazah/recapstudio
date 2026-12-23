import os
import subprocess
import wave
from pathlib import Path
from threading import Event

import pytest

from backend.generation.source import prepare
from backend.project.video import audio_tracks, inspect_film


def _film(root: Path, *, sound: bool = True) -> Path:
    path = root / "серия 1.mkv"
    args = [
        os.getenv("RECAP_FFMPEG", "ffmpeg"),
        "-v",
        "error",
        "-itsoffset",
        "0.25",
        "-f",
        "lavfi",
        "-i",
        "color=s=32x32:r=2997/125:d=2",
    ]
    if sound:
        for delay, sign in [("0", "+"), ("0.625", "-")]:
            args.extend(
                [
                    "-itsoffset",
                    delay,
                    "-f",
                    "lavfi",
                    "-i",
                    f"aevalsrc='{sign}0.5*(lt(t,0.1)+gt(t,0.9))':s=48000:d=1",
                ]
            )
    subprocess.run(
        [
            *args,
            "-map",
            "0",
            *(["-map", "1", "-map", "2"] if sound else []),
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    return path


# @verifies REQ-GEN-001
# @verifies REQ-GEN-003
def test_original_clock_and_absolute_track_index(tmp_path: Path) -> None:
    film = _film(tmp_path)
    assert str(inspect_film(film).source.fps) == "2997/125"
    assert [track.index for track in audio_tracks(film)] == [1, 2]
    for index, offset, sign in [(1, -250, 1), (2, 375, -1)]:
        with prepare(film, index, Event()) as audio:
            assert (audio.offset_ms, audio.duration_ms) == (offset, 1000)
            with wave.open(str(audio.path), "rb") as wav:
                assert wav.getparams()[:4] == (1, 2, 16000, 16000)
                for position in (800, 8000, 15200):
                    wav.setpos(position)
                    value = int.from_bytes(wav.readframes(1), "little", signed=True)
                    if position == 8000:
                        assert value == 0
                    else:
                        assert sign * value > 15000
        assert not audio.path.parent.exists()


# @verifies REQ-GEN-001
@pytest.mark.parametrize(("sound", "index"), [(False, 1), (True, 3), (True, 0)])
def test_missing_track(tmp_path: Path, sound: bool, index: int) -> None:
    film = _film(tmp_path, sound=sound)
    with pytest.raises(ValueError, match="дорож"), prepare(film, index, Event()):
        pytest.fail("Подмена выбранной дорожки")


# @verifies REQ-GEN-015
def test_consumer_failure_preserves_existing_wav(tmp_path: Path) -> None:
    film = _film(tmp_path)
    existing = tmp_path / "film.wav"
    existing.write_bytes(b"original")
    with pytest.raises(RuntimeError, match="ASR"), prepare(film, 1, Event()) as audio:
        assert audio.path.is_file()
        raise RuntimeError("ASR")
    assert not audio.path.parent.exists()
    assert existing.read_bytes() == b"original"
