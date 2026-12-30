"""Выборка всей серии для локального анализа, без монтажных окон."""

from bisect import bisect_right
from collections.abc import Callable, Generator, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import batched, islice
from math import ceil
from threading import Event

from backend.contracts import Frames
from backend.contracts.generation import Segment, Transcript
from backend.generation.action_frames import Motion, bursts
from backend.project import AdmittedVideo, ProjectFile
from backend.project.admission import admit
from backend.shots import _check_film, _detect
from backend.shots.decode import decode

_GROUP = 8


@dataclass(frozen=True)
class StoryFrame:
    frame_id: str
    time_ms: int
    png: bytes
    cut_before: bool = False
    series: int | None = None


@dataclass
class StoryBatch:
    frames: tuple[StoryFrame, ...]
    segments: tuple[Segment, ...]
    start_ms: int
    end_ms: int


# @requirement REQ-GEN-004
def _samples(start: int, end: int, fps: Fraction) -> Iterator[tuple[int, int]]:
    """Номер кадра в центре и исключающая граница его части плана."""
    length = end - start
    duration = length / fps
    if duration <= 10:
        count = 1 + sum(duration > limit for limit in (1, 3, 6))
    else:
        count = ceil(duration / 2)
    count = min(count, length)
    for i in range(count):
        yield (
            start + (2 * i + 1) * length // (2 * count),
            start + (i + 1) * length // count,
        )


def _time_ms(video: AdmittedVideo, index: int) -> int:
    if index == len(video.pts):
        return round(video.duration_seconds * 1000)
    ticks = video.pts[index] - video.pts[0]
    return round(ticks * video.film.source.time_base * 1000)


@dataclass(frozen=True)
class _Sample:
    position: int
    end: int
    cut_before: bool
    series: int | None


# @requirement REQ-GEN-017
def _groups(
    samples: list[tuple[int, int]], cuts: tuple[int, ...], series: list[tuple[int, ...]]
) -> list[list[_Sample]]:
    positions = {i for i, _ in samples}
    membership: dict[int, int] = {}
    for points in series:
        positions.update(points)
        # Включаем и исходную опору, если она оказалась внутри серии.
        membership.update(dict.fromkeys(range(points[0], points[-1] + 1), points[0]))
    ordered = sorted(positions)
    groups: list[list[_Sample]] = []
    current: list[_Sample] = []
    boundaries = iter(end for _, end in samples)
    end = next(boundaries)
    previous_shot = 0
    for n, i in enumerate(ordered):
        if i >= end:
            end = next(boundaries)
        # Границы исходных частей сохраняем; делим только дополненную часть.
        right = end
        if n + 1 < len(ordered) and ordered[n + 1] < end:
            right = (i + ordered[n + 1] + 1) // 2
        shot = bisect_right(cuts, i)
        current.append(_Sample(i, right, shot != previous_shot, membership.get(i)))
        previous_shot = shot
        if len(current) == _GROUP:
            split = _GROUP
            if (
                n + 1 < len(ordered)
                and (key := membership.get(ordered[n + 1])) is not None
            ):
                while split > 1 and current[split - 1].series == key:
                    split -= 1
            groups.append(current[:split])
            current = current[split:]
    if current:
        groups.append(current)
    return groups


# @requirement REQ-GEN-005
def _batches(
    video: AdmittedVideo,
    groups: list[list[_Sample]],
    segments: list[Segment],
    checkpoint: Callable[[], None],
) -> Generator[StoryBatch]:
    # T32 выдаёт непересекающиеся фразы по порядку. Середина на границе
    # относится к правой группе. Звук до/после видео остаётся в первой/
    # последней группе с исходными метками, не удлиняя интервал видео.
    cursor = start_ms = 0
    # decode сначала пишет весь проход на диск. Ограничиваем объём PNG
    # на диске и читаем в память только текущую группу.
    for chunk in batched(groups, 16):
        checkpoint()
        positions = [sample.position for group in chunk for sample in group]
        with closing(decode(video, positions, 512, checkpoint=checkpoint)) as decoded:
            for group in chunk:
                checkpoint()
                frames = tuple(
                    StoryFrame(
                        f"f{i}",
                        _time_ms(video, i),
                        png,
                        sample.cut_before,
                        sample.series,
                    )
                    for sample, (i, png) in zip(
                        group, islice(decoded, len(group)), strict=True
                    )
                )
                end = group[-1].end
                end_ms = _time_ms(video, end)
                first = cursor
                while cursor < len(segments):
                    phrase = segments[cursor]
                    midpoint = (phrase["startMs"] + phrase["endMs"]) // 2
                    if end < len(video.pts) and midpoint >= end_ms:
                        break
                    cursor += 1
                yield StoryBatch(
                    frames, tuple(segments[first:cursor]), start_ms, end_ms
                )
                checkpoint()
                start_ms = end_ms
            # Дочитать проверку отсутствия лишних пакетов в decode.
            if next(decoded, None) is not None:
                raise ValueError("FFmpeg: лишние кадры")


# @requirement REQ-GEN-002
# @requirement REQ-GEN-015
@contextmanager
def story_batches(
    project: ProjectFile, transcript: Transcript, stop: Event
) -> Iterator[tuple[int, Iterator[StoryBatch]]]:
    video = admit(project, stop)
    film = project.draft.film
    assert film is not None  # проверено admit

    def checkpoint() -> None:
        if stop.is_set():
            raise InterruptedError("Выборка кадров отменена")

    motion = Motion(len(video.pts))
    region = _detect(
        video, Frames(0, len(video.pts)), checkpoint, observe=motion.observe
    )
    samples: list[tuple[int, int]] = []
    start = 0
    for end in (*region.cuts, len(video.pts)):
        checkpoint()
        samples.extend(_samples(start, end, video.film.source.fps))
        start = end
    _check_film(film, video)
    series = bursts(motion.scores, region.cuts, video.film.source.fps, checkpoint)
    groups = _groups(samples, region.cuts, series)
    with closing(
        _batches(video, groups, transcript["segments"], checkpoint)
    ) as batches:
        yield len(groups), batches
        checkpoint()
        _check_film(film, video)
