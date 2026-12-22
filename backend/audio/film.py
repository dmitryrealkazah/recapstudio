"""Непрерывный исходник A1 с теми же номерами кадров, что и V1."""

import os
import struct
import subprocess
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from sys import platform
from tempfile import NamedTemporaryFile, TemporaryFile
from typing import IO

from backend.project.video import AdmittedVideo, AudioTrack

_RATE = 48_000
_BLOCK = 4  # два канала s16le


def _check_cancelled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise InterruptedError("Подготовка звука фильма отменена")


# @requirement REQ-AUD-006
def _filters(video: AdmittedVideo, samples: int) -> str:
    start = video.pts[0] * video.film.source.time_base
    # Сначала отсекаем звук вне фильма. Пустое пересечение — ошибка, а не
    # успешная запись одной тишины. Учитываем округление PTS в MKV до мс.
    filters = [
        f"asetpts=PTS-({start})/TB",
        f"atrim=start=0:end={float(video.duration_seconds):.9f}",
        "aresample=48000:async=1:first_pts=0:min_hard_comp=0.002",
    ]
    if video.film.source.fps == Fraction(2997, 125):
        # D3: на каждый миллион исходных отсчётов приходится ровно 999999
        # на таймлайне. Временные частоты задают это отношение без округления.
        filters.extend(("asetrate=1000000", "aresample=999999", "asetrate=48000"))
    filters.append(f"atrim=end_sample={samples}")
    return ",".join(filters)


def _decode(args: list[str], output: IO[bytes], cancelled: Callable[[], bool]) -> None:
    with (
        TemporaryFile() as errors,
        subprocess.Popen(args, stdout=output, stderr=errors) as process,
    ):
        try:
            while process.poll() is None:
                _check_cancelled(cancelled)
                try:
                    process.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.kill()
        errors.seek(0)
        detail = errors.read(4096).decode(errors="replace").strip()
        if process.returncode or detail:
            raise ValueError(f"Ошибка звука FFmpeg ({process.returncode}): {detail}")


# @requirement REQ-AUD-006
# @requirement REQ-OUT-005
def prepare_film_audio(
    video: AdmittedVideo,
    track: AudioTrack,
    destination: Path,
    *,
    cancelled: Callable[[], bool] = lambda: False,
) -> None:
    """Записать новый WAV в существующий каталог; отмена — InterruptedError."""
    _check_cancelled(cancelled)
    if destination.exists():
        raise FileExistsError(destination)
    if type(track.index) is not int or track.index < 0:
        raise ValueError("Неверный индекс дорожки фильма")
    source = video.film.source
    path = Path(source.normalized_path)
    samples = len(video.pts) * _RATE / video.timeline_fps
    if (
        not samples
        or samples.denominator != 1
        or video.timeline_fps != video.film.timeline_fps
    ):
        raise ValueError("Неверная сетка кадров для звука фильма")
    size = int(samples) * _BLOCK
    if size + 36 > 0xFFFFFFFF:
        raise ValueError("Звук фильма превышает размер WAV RIFF")
    # Размер уже известен. FFmpeg пишет PCM прямо за заголовком без второй
    # копии фильма и без неограниченного буфера в памяти.
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        size + 36,
        b"WAVE",
        b"fmt ",
        16,
        1,
        2,
        _RATE,
        _RATE * _BLOCK,
        _BLOCK,
        16,
        b"data",
        size,
    )
    args = [
        os.environ.get("RECAP_FFMPEG", "ffmpeg"),
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-copyts",
        "-reinit_filter",
        "0",
        "-protocol_whitelist",
        "file",
        "-f",
        "matroska",
        "-i",
        str(path),
        "-map",
        f"0:{track.index}",
        "-vn",
        "-sn",
        "-dn",
        "-af",
        _filters(video, int(samples)),
        "-ac",
        "2",
        "-ar",
        str(_RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    pending: Path | None = None
    try:
        with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
            pending = Path(temp.name)
            temp.write(header)
            temp.flush()
            _decode(args, temp.file, cancelled)
            written = temp.seek(0, os.SEEK_END) - len(header)
            if not 0 < written <= size or written % _BLOCK:
                raise ValueError("Пустой или неполный PCM фильма")
            # Если дорожка кончилась раньше видео, остаток заполняется нулями.
            temp.truncate(len(header) + size)
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (source.size_bytes, source.mtime_ns):
            raise ValueError("Фильм изменился после проверки")
        _check_cancelled(cancelled)
        # @requirement REQ-OUT-008
        if platform == "win32":
            os.rename(pending, destination)
            pending = None
        else:
            os.link(pending, destination)
    finally:
        if pending is not None:
            pending.unlink()
