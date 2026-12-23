"""Два прохода по участку: миниатюры детектора, затем только нужные PNG."""

import os
import subprocess
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.project import AdmittedVideo


def _selection(positions: Sequence[int], offset: int) -> str:
    # В длинном объединении линейная сумма eq() проверяла бы все позиции на каждом кадре.
    first, last = positions[0] - offset, positions[-1] - offset
    if last - first + 1 == len(positions):
        return f"between(n,{first},{last})"
    middle = len(positions) // 2
    left = _selection(positions[:middle], offset)
    right = _selection(positions[middle:], offset)
    return f"if(lt(n,{positions[middle] - offset}),{left},{right})"


def decode(
    video: AdmittedVideo,
    positions: Sequence[int],
    long_side: int | None = None,
    *,
    checkpoint: Callable[[], None] | None = None,
) -> Generator[tuple[int, bytes]]:
    source = video.film.source
    pts = video.pts
    first, last = positions[0], positions[-1]
    tick = source.time_base
    seek = []
    if (pts[first] - pts[0]) * tick > 1:
        # Абсолютный PTS; не полагаемся на начало контейнера или точность -ss.
        micros = int((pts[first] * tick - 1) * 1_000_000)
        seek = ["-seek_timestamp", "1", "-ss", f"{micros}us", "-noaccurate_seek"]

    filters = [f"trim=start_pts={pts[first]}:end_pts={pts[last] + 1}"]
    if long_side is None:
        filters.append("scale=32:18:flags=area")
        encoder = ["-c:v", "rawvideo", "-f", "rawvideo"]
    else:
        if len(positions) != last - first + 1:
            filters.append(f"select='{_selection(positions, first)}'")
        w, h = source.width, source.height
        scale = min(1.0, long_side / max(w, h))
        filters.append(f"scale={max(1, round(w * scale))}:{max(1, round(h * scale))}")
        encoder = ["-c:v", "png", "-f", "image2pipe"]
    filters.append("format=rgb24")

    with TemporaryDirectory() as directory:
        root = Path(directory)
        graph = root / "filters"
        graph.write_text(",".join(filters), encoding="ascii")
        stats = root / "packets"
        data = root / "pixels"
        command = [
            os.getenv("RECAP_FFMPEG", "ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-copyts",
            *seek,
            "-protocol_whitelist",
            "file",
            "-f",
            "matroska",
            "-noautorotate",
            "-i",
            source.normalized_path,
            "-map",
            f"0:{source.stream_index}",
            "-/filter:v",
            str(graph),
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            str(tick),
            "-stats_mux_pre",
            str(stats),
            "-stats_mux_pre_fmt",
            "{pts} {size}",
            *encoder,
            str(data),
        ]
        # @requirement REQ-RUN-005
        # FFmpeg пишет весь проход до выдачи первого кадра. Не оставляем
        # процесс работать с временными файлами при исключении из checkpoint.
        with (
            (root / "errors").open("w+b") as errors,
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=errors,
            ) as process,
        ):
            try:
                while True:
                    try:
                        code = process.wait(
                            timeout=0.2 if checkpoint is not None else None
                        )
                        break
                    except subprocess.TimeoutExpired:
                        if checkpoint is not None:
                            checkpoint()
            finally:
                if process.poll() is None:
                    process.kill()
            errors.seek(0)
            reason = errors.read().decode(errors="replace").strip()
            if code or reason:
                raise ValueError(f"Ошибка FFmpeg ({code}): {reason}")
        with stats.open(encoding="ascii") as packets, data.open("rb") as stream:
            for frame in positions:
                fields = packets.readline().split()
                if len(fields) != 2 or int(fields[0]) != pts[frame]:
                    raise ValueError(f"FFmpeg: не подтверждён PTS кадра {frame}")
                size = int(fields[1])
                pixels = stream.read(size)
                if (
                    len(pixels) != size
                    or not pixels
                    or (long_side is None and size != 32 * 18 * 3)
                ):
                    raise ValueError(f"FFmpeg: неполный кадр {frame}")
                yield frame, pixels
            if packets.readline() or stream.read(1):
                raise ValueError("FFmpeg: лишние кадры")
