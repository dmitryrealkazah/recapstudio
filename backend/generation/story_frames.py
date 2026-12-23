"""Выборка всей серии для локального анализа, без монтажных окон."""

from collections.abc import Callable, Generator, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import batched
from math import ceil
from threading import Event

from backend.contracts import Frames
from backend.contracts.generation import Segment, Transcript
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


# @requirement REQ-GEN-005
def _batches(
    video: AdmittedVideo,
    samples: list[tuple[int, int]],
    segments: list[Segment],
    checkpoint: Callable[[], None],
) -> Generator[StoryBatch]:
    # T32 выдаёт непересекающиеся фразы по порядку. Середина на границе
    # относится к правой группе. Звук до/после видео остаётся в первой/
    # последней группе с исходными метками, не удлиняя интервал видео.
    cursor = start_ms = 0
    # decode сначала пишет весь проход на диск. Ограничиваем объём PNG
    # на диске и читаем в память только текущую группу.
    for chunk in batched(samples, 16 * _GROUP):
        checkpoint()
        positions = [position for position, _ in chunk]
        with closing(decode(video, positions, 512, checkpoint=checkpoint)) as decoded:
            for group, pixels in zip(
                batched(chunk, _GROUP), batched(decoded, _GROUP), strict=True
            ):
                checkpoint()
                frames = tuple(
                    StoryFrame(f"f{i}", _time_ms(video, i), png) for i, png in pixels
                )
                end = group[-1][1]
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

    region = _detect(video, Frames(0, len(video.pts)), checkpoint)
    samples: list[tuple[int, int]] = []
    start = 0
    for end in (*region.cuts, len(video.pts)):
        checkpoint()
        samples.extend(_samples(start, end, video.film.source.fps))
        start = end
    _check_film(film, video)
    with closing(
        _batches(video, samples, transcript["segments"], checkpoint)
    ) as groups:
        yield ceil(len(samples) / _GROUP), groups
        checkpoint()
        _check_film(film, video)
