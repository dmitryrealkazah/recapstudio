"""Подготовка выбранного звука на исходной шкале MKV, без поправки D3."""

import os
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from backend.contracts.generation import AudioSource
from backend.project.video import _run, audio_tracks


def _first_time(stats: Path) -> Fraction:
    with stats.open(encoding="ascii") as data:
        line = data.readline()
    if not line:
        raise ValueError("Нет декодированных кадров выбранного потока")
    pts, base = line.split()
    return int(pts) * Fraction(base)


# @requirement REQ-GEN-003
def _decode(film: Path, index: int, root: Path, stop: Event) -> AudioSource:
    video = root / "video.pts"
    audio = root / "audio.pts"
    wav = root / "speech.wav"
    # Берём время именно декодированного кадра и первого блока после ресемплинга:
    # начало пакетов не учитывает перестановку кадров и задержку кодека.
    result = _run(
        [
            os.getenv("RECAP_FFMPEG", "ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-copyts",
            "-protocol_whitelist",
            "file",
            "-f",
            "matroska",
            "-i",
            str(film),
            "-map",
            "0:V:0",
            "-frames:v",
            "1",
            "-fps_mode",
            "passthrough",
            "-enc_time_base:v",
            "demux",
            "-stats_enc_pre",
            str(video),
            "-stats_enc_pre_fmt",
            "{pts} {tb}",
            "-f",
            "null",
            "-",
            "-map",
            f"0:{index}",
            "-af",
            "aresample=16000:async=1:min_hard_comp=0.002",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            "-stats_enc_pre",
            str(audio),
            "-stats_enc_pre_fmt",
            "{pts} {tb}",
            str(wav),
        ],
        stop,
    )
    if stop.is_set():
        raise InterruptedError("Подготовка звука отменена")
    if result.returncode or result.stderr.strip():
        raise ValueError(f"Ошибка FFmpeg: {result.stderr.decode(errors='replace')}")
    offset = _first_time(audio) - _first_time(video)
    with wave.open(str(wav), "rb") as sound:
        duration = Fraction(sound.getnframes(), sound.getframerate())
    if round(duration * 1000) <= 0:
        raise ValueError("Пустой звук фильма")
    return AudioSource(wav, round(offset * 1000), round(duration * 1000))


# @requirement REQ-GEN-001
# @requirement REQ-GEN-015
@contextmanager
def prepare(film: Path, stream_index: int, stop: Event) -> Iterator[AudioSource]:
    """Внутри with: время фильма в мс = время WAV в мс + offset_ms."""
    if stop.is_set():
        raise InterruptedError("Подготовка звука отменена")
    if type(stream_index) is not int or stream_index < 0:
        raise ValueError("Неверный индекс звуковой дорожки")
    before = film.stat()
    tracks = audio_tracks(film, stop=stop)
    if not tracks:
        raise ValueError("В MKV нет звуковых дорожек")
    if not any(track.index == stream_index for track in tracks):
        raise ValueError(f"Нет звуковой дорожки с индексом {stream_index}")
    with TemporaryDirectory(prefix="recap-speech-") as directory:
        source = _decode(film, stream_index, Path(directory), stop)
        after = film.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Фильм изменился при подготовке звука")
        yield source
