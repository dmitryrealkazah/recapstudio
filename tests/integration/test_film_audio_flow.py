import shutil
import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import pytest

from backend.audio.film import prepare_film_audio
from backend.project.video import AdmittedVideo, admit_video, audio_tracks

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="Нужны FFmpeg и FFprobe",
)


def _film(path: Path, fps: str = "25", delay: str | None = None) -> AdmittedVideo:
    # При 25 кадрах/с звук 0 (моно, 44.1 кГц) начинается на 0.4 с раньше картинки.
    # Звук 2 (стерео) имеет пропуск между 0.3 и 0.5 с относительно себя.
    offset = "0.4" if fps == "25" else "0"
    change = "0.6" if fps == "25" else "0.2"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-itsoffset",
            offset,
            "-f",
            "lavfi",
            "-i",
            f"color=s=32x32:r={fps}:d=2",
            "-f",
            "lavfi",
            "-i",
            f"aevalsrc=if(lt(t\\,{change})\\,-0.5\\,0.5):s=44100:d=3",
            "-itsoffset",
            delay or change,
            "-f",
            "lavfi",
            "-i",
            (
                "aevalsrc=0.25|-0.25:s=48000:d=1,asetnsamples=n=480,"
                "aselect=not(between(n\\,30\\,49))"
            ),
            "-map",
            "1:a",
            "-map",
            "0:v",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    return admit_video(path)


def _read(path: Path, samples: int) -> bytes:
    with wave.open(str(path)) as wav:
        assert wav.getparams()[:4] == (2, 2, 48000, samples)
        data: bytes = wav.readframes(samples)
        assert len(data) == samples * 4
        return data


# @verifies REQ-AUD-006
# @verifies REQ-OUT-005
@pytest.mark.parametrize(
    "rate,step", [("25", 1920), ("24000/1001", 2002), ("2997/125", 2002)]
)
def test_absolute_tracks_and_video_origin(tmp_path: Path, rate: str, step: int) -> None:
    path = tmp_path / "Две дорожки.mkv"
    video = _film(path, rate)
    original = path.read_bytes()
    early, late = audio_tracks(path)
    assert (early.index, late.index) == (0, 2)
    samples = len(video.pts) * step
    wav = tmp_path / "film.wav"
    prepare_film_audio(video, late, wav)
    data = _read(wav, samples)
    signal = b"\x00\x20\x00\xe0"
    if rate == "25":
        assert data == (
            bytes(9600 * 4)
            + signal * 14400
            + bytes(9600 * 4)
            + signal * 24000
            + bytes(38400 * 4)
        )
    else:
        assert data[: 9500 * 4] == bytes(9500 * 4)
        assert data[12000 * 4 : 12001 * 4] == signal
        assert data[58000 * 4 :] == bytes((samples - 58000) * 4)

    other = tmp_path / "mono.wav"
    prepare_film_audio(video, early, other)
    data = _read(other, samples)
    for i, sign in ((0, -1), (9400, -1), (9800, 1), (samples - 1, 1)):
        pair = data[i * 4 : i * 4 + 4]
        assert pair[:2] == pair[2:]
        assert sign * int.from_bytes(pair[:2], "little", signed=True) > 5000
    assert path.read_bytes() == original


# @verifies REQ-AUD-006
def test_d3_changes_audio_speed_not_just_length(tmp_path: Path) -> None:
    path = tmp_path / "2997.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=16x16:r=2997/125:d=127",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*gte(n\\,6000000):s=48000:d=127",
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    video = admit_video(path)
    wav = tmp_path / "film.wav"
    prepare_film_audio(video, audio_tracks(path)[0], wav)
    with wave.open(str(wav)) as reader:
        assert reader.getnframes() == len(video.pts) * 2002
        # К 125 с накопилось шесть отсчётов разницы с исходным звуком.
        reader.setpos(5999993)
        assert int.from_bytes(reader.readframes(1)[:2], "little", signed=True) < 5000
        assert int.from_bytes(reader.readframes(1)[:2], "little", signed=True) > 5000


# @verifies REQ-OUT-008
def test_failure_cancel_and_no_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "film.mkv"
    video = _film(path, delay="3")
    track, outside = audio_tracks(path)
    wav = tmp_path / "film.wav"
    for invalid in (outside, replace(track, index=1), replace(track, index=44)):
        with pytest.raises(ValueError):
            prepare_film_audio(video, invalid, wav)
        assert list(tmp_path.iterdir()) == [path]

    with pytest.raises(InterruptedError):
        prepare_film_audio(
            video, track, wav, cancelled=lambda: len(list(tmp_path.iterdir())) > 1
        )
    assert list(tmp_path.iterdir()) == [path]
    wav.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        prepare_film_audio(video, track, wav)
    assert wav.read_bytes() == b"old"


# @verifies REQ-AUD-006
def test_damaged_matroska_does_not_become_silent_tail(tmp_path: Path) -> None:
    path = tmp_path / "film.mkv"
    video = _film(path)
    track = audio_tracks(path)[0]
    with path.open("r+b") as file:
        file.truncate(path.stat().st_size // 2)
    with pytest.raises(ValueError, match="FFmpeg"):
        prepare_film_audio(video, track, tmp_path / "film.wav")
    assert list(tmp_path.iterdir()) == [path]
