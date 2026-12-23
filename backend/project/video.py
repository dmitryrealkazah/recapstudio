import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from threading import Event
from typing import Any

from backend.contracts import Source

_NTSC = Fraction(24000, 1001)
_TIMELINE = {_NTSC: _NTSC, Fraction(25): Fraction(25), Fraction(2997, 125): _NTSC}
_PICTURE_FIELDS = (
    "profile",
    "level",
    "field_order",
    "sample_aspect_ratio",
    "color_range",
    "color_space",
    "color_transfer",
    "color_primaries",
)


@dataclass(frozen=True)
class Film:
    source: Source
    pixel_format: str
    raw_bits: int | None
    r_frame_rate: Fraction
    frame_count: int | None
    picture: tuple[tuple[str, str], ...]

    @property
    def duration_seconds(self) -> Fraction:
        return self.source.duration_ticks * self.source.time_base

    @property
    def timeline_fps(self) -> Fraction:
        """Частота для расчёта границ; сама по себе не подтверждает сетку PTS."""
        fps = _TIMELINE.get(self.source.fps)
        if fps is None:
            raise ValueError(f"Неподдерживаемая частота {self.source.fps}")
        return fps


@dataclass(frozen=True)
class AdmittedVideo:
    film: Film
    pts: tuple[int, ...]
    timeline_fps: Fraction

    @property
    def duration_seconds(self) -> Fraction:
        return len(self.pts) / self.film.source.fps


@dataclass(frozen=True)
class AudioTrack:
    index: int
    language: str
    title: str
    is_default: bool


# @requirement REQ-AUD-004
def audio_tracks(path: Path, *, stop: Event | None = None) -> tuple[AudioTrack, ...]:
    if not path.is_absolute() or path.suffix.lower() != ".mkv" or not path.is_file():
        raise ValueError(f"Нужен доступный MKV: {path}")
    data = _probe(
        path,
        "a",
        "stream=index:stream_disposition=default:stream_tags=language,title",
        stop=stop,
    )
    streams = data.get("streams")
    if not isinstance(streams, list):
        raise TypeError("FFprobe не вернул список звуковых дорожек")
    tracks = []
    seen: set[int] = set()
    for stream in streams:
        if not isinstance(stream, dict):
            raise TypeError("Неверное описание звуковой дорожки FFprobe")
        index = stream.get("index")
        disposition = stream.get("disposition")
        tags = stream.get("tags", {})
        if (
            type(index) is not int
            or index < 0
            or index in seen
            or not isinstance(disposition, dict)
            or type(disposition.get("default")) is not int
            or disposition["default"] not in (0, 1)
            or not isinstance(tags, dict)
            or not isinstance(tags.get("language", ""), str)
            or not isinstance(tags.get("title", ""), str)
        ):
            raise ValueError("Неверные метаданные звуковой дорожки FFprobe")
        seen.add(index)
        tracks.append(
            AudioTrack(
                index,
                tags.get("language", ""),
                tags.get("title", ""),
                bool(disposition["default"]),
            )
        )
    return tuple(tracks)


# @requirement REQ-RUN-005
def _run(command: list[str], stop: Event | None) -> subprocess.CompletedProcess[bytes]:
    # На Windows наследование канала команд может блокировать запуск
    # дочернего процесса, пока backend читает stdin.
    if stop is None:
        return subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, check=False
        )
    if stop.is_set():
        raise InterruptedError("Проверка видео отменена")
    with subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        try:
            while not stop.is_set():
                try:
                    out, err = proc.communicate(timeout=0.2)
                    return subprocess.CompletedProcess(
                        command, proc.returncode, out, err
                    )
                except subprocess.TimeoutExpired:
                    continue
            raise InterruptedError("Проверка видео отменена")
        except BaseException:
            proc.kill()
            proc.communicate()
            raise


def _probe(
    path: Path, selector: str, entries: str, *options: str, stop: Event | None = None
) -> dict[str, Any]:
    result = _run(
        [
            os.getenv("RECAP_FFPROBE", "ffprobe"),
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-f",
            "matroska",
            "-select_streams",
            selector,
            *options,
            "-show_entries",
            entries,
            "-of",
            "json",
            str(path),
        ],
        stop,
    )
    # При обрыве Matroska FFprobe может вернуть код 0 и корректный JSON.
    if result.returncode or result.stderr.strip():
        reason = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"Ошибка чтения FFprobe ({result.returncode}): {reason}")
    data = json.loads(result.stdout)
    if not isinstance(data, dict) or "error" in data:
        raise ValueError("Неверный ответ FFprobe")
    return data


def _duration(stream: dict[str, Any], tick: Fraction, start: int) -> int:
    if "duration_ts" in stream:
        return int(stream["duration_ts"])
    # FFmpeg записывает в DURATION Matroska конец дорожки, включая смещение.
    end = stream.get("tags", {}).get("DURATION")
    if not end:
        raise ValueError("Не подтверждена длительность видеопотока")
    hours, minutes, seconds = end.split(":")
    return (
        round((int(hours) * 3600 + int(minutes) * 60 + Fraction(seconds)) / tick)
        - start
    )


def _frame_rate(value: str) -> Fraction:
    try:
        rate = Fraction(value)
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise ValueError(f"Не удалось определить частоту кадров: {value}") from exc
    if rate <= 0:
        raise ValueError(f"Неверная частота кадров: {value}")
    return rate


# @requirement REQ-CACHE-003
def inspect_film(path: Path, *, stop: Event | None = None) -> Film:
    """Быстрый признак первого видеопотока, исключая обложки."""
    if path.suffix.lower() != ".mkv" or not path.is_file():
        raise ValueError(f"Нужен доступный MKV: {path}")
    path = path.resolve(strict=True)
    stat = path.stat()
    data = _probe(
        path,
        "V:0",
        "stream=index,codec_name,width,height,time_base,start_pts,duration_ts,"
        "avg_frame_rate,r_frame_rate,pix_fmt,bits_per_raw_sample,nb_frames,"
        f"{','.join(_PICTURE_FIELDS)}:stream_tags=DURATION,NUMBER_OF_FRAMES",
        stop=stop,
    )
    after = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Фильм изменился во время чтения метаданных")
    if not data.get("streams"):
        raise ValueError("Нет видеопотока")
    try:
        (stream,) = data["streams"]
        tick = Fraction(stream["time_base"])
        start = int(stream["start_pts"])
        source = Source(
            os.path.normcase(str(path)),
            stat.st_size,
            stat.st_mtime_ns,
            int(stream["index"]),
            stream["codec_name"],
            int(stream["width"]),
            int(stream["height"]),
            tick,
            start,
            _duration(stream, tick, start),
            _frame_rate(stream["avg_frame_rate"]),
        )
        if tick <= 0 or min(source.width, source.height, source.duration_ticks) <= 0:
            raise ValueError("Неверные параметры видеопотока")
        count = stream.get("nb_frames", stream.get("tags", {}).get("NUMBER_OF_FRAMES"))
        bits = stream.get("bits_per_raw_sample")
        return Film(
            source,
            stream["pix_fmt"],
            int(bits) if bits is not None else None,
            _frame_rate(stream["r_frame_rate"]),
            int(count) if count is not None else None,
            tuple((key, str(stream[key])) for key in _PICTURE_FIELDS if key in stream),
        )
    except (KeyError, TypeError, AttributeError, ZeroDivisionError) as exc:
        raise ValueError(f"Неполные параметры видеопотока: {exc}") from exc


def _read_pts(path: Path, film: Film, stop: Event | None = None) -> tuple[int, ...]:
    source = film.source
    data = _probe(
        path.resolve(strict=True),
        str(source.stream_index),
        "packet=pts:stream=nb_read_packets",
        "-count_packets",
        stop=stop,
    )
    try:
        packets = data["packets"]
        count = int(data["streams"][0]["nb_read_packets"])
        values = [packet["pts"] for packet in packets]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Нет PTS или числа прочитанных пакетов") from exc
    if len(values) != count:
        raise ValueError("Неполный набор видеопакетов")
    return _validate_pts(film, values)


def _validate_pts(film: Film, values: list[int]) -> tuple[int, ...]:
    source = film.source
    count = len(values)
    if count < 2 or any(type(value) is not int for value in values):
        raise ValueError("Недостаточно данных PTS для подтверждения частоты")
    if film.frame_count not in (None, count):
        raise ValueError("Неполный набор видеопакетов")
    pts = tuple(sorted(values))
    if pts[0] != source.start_pts:
        raise ValueError("Первый PTS не совпадает с началом видеопотока")
    step = 1 / (source.time_base * source.fps)
    if step < 1:
        raise ValueError("Временная база слишком груба для проверки каждого кадра")
    for i, value in enumerate(pts):
        delta = (value - pts[0]) * step.denominator - i * step.numerator
        if (i and value == pts[i - 1]) or 2 * abs(delta) > step.denominator:
            raise ValueError(f"PTS {value} кадра {i} вне сетки {source.fps}")
    # Конец дорожки может складываться из отдельно округлённых PTS и длительности кадра.
    # При такте на кадр округления нет. Иначе в допуск не должно попасть
    # и соседнее число кадров: до него от измеренной длины step - error тактов.
    tolerance = 0 if step == 1 else 1
    error = abs(count * step - source.duration_ticks)
    if error > tolerance or step - error <= tolerance:
        raise ValueError("Число PTS не подтверждает длительность видеопотока")
    return pts


# @requirement REQ-PRJ-003
def admit_video(path: Path) -> AdmittedVideo:
    return _admit_video(path, _read_pts)


def _admit_video(
    path: Path,
    read_pts: Callable[[Path, Film], tuple[int, ...]],
    *,
    stop: Event | None = None,
) -> AdmittedVideo:
    try:
        film = inspect_film(path) if stop is None else inspect_film(path, stop=stop)
        source = film.source
        if (
            source.codec != "h264"
            or film.pixel_format not in ("yuv420p", "yuvj420p")
            or film.raw_bits not in (None, 8)
        ):
            raise ValueError(
                f"Неподдерживаемое видео: {source.codec}, {film.pixel_format}, бит: {film.raw_bits}"
            )
        timeline_fps = film.timeline_fps
        pts = read_pts(path, film)
        current = inspect_film(path) if stop is None else inspect_film(path, stop=stop)
        if film != current:
            raise ValueError("Фильм изменился во время проверки")
        return AdmittedVideo(film, pts, timeline_fps)
    except InterruptedError:
        raise
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"{exc}. Подготовьте самостоятельно MKV с H.264 8 бит 4:2:0 "
            "и постоянной частотой 24000/1001, 25 или 2997/125 кадров/с."
        ) from exc
