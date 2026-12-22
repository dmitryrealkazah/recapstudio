"""Достройка карты и изображений текущей сборки."""

from bisect import bisect_left
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction

from backend import shots
from backend.cache import Cache, Transform
from backend.contracts import CheckedRegion, Frames, Image, Phrase
from backend.project import AdmittedVideo, ProjectFile
from backend.script import TextPhrase


@dataclass(frozen=True)
class WindowResult:
    search: shots.ShotSearch
    coverage: Fraction
    missing: tuple[Frames, ...]
    reused_png: int


# @requirement REQ-PRJ-006
# @requirement REQ-RUN-005
def analyze_windows(
    opened: ProjectFile,
    video: AdmittedVideo,
    phrases: tuple[Phrase, ...] | tuple[TextPhrase, ...],
    *,
    checkpoint: Callable[[], None] = shots._noop,
) -> WindowResult:
    checkpoint()
    analysis = opened.draft.require_analysis()
    film = opened.draft.film
    if film is None:
        raise ValueError("Выберите MKV")
    cache = Cache(opened, video)
    version, settings = shots.DETECTOR_VERSION, shots.DETECTOR_SETTINGS
    previous = deque(cache.regions(version, settings))
    missing: list[Frames] = []
    reused = 0

    # @requirement REQ-CACHE-007
    def extend(video: AdmittedVideo, span: Frames) -> tuple[int, ...]:
        checkpoint()
        region = shots._detect(video, span, checkpoint)
        shots._check_film(film, video)
        cache.put_region(region)
        missing.append(span)
        return region.cuts

    # @requirement REQ-CACHE-006
    # @requirement REQ-SEL-001
    def detect(video: AdmittedVideo, span: Frames) -> CheckedRegion:
        # Оба списка идут по фильму. Не снимаем с очереди участок,
        # если его хвост может покрыть следующее объединение окон.
        cursor = span.start
        cuts: list[int] = []
        while previous and previous[0].frames.start < span.end:
            checkpoint()
            old = previous[0]
            if old.frames.end <= cursor:
                previous.popleft()
                continue
            if cursor < old.frames.start:
                cuts.extend(extend(video, Frames(cursor, old.frames.start)))
                cursor = old.frames.start
            stop = min(span.end, old.frames.end)
            cuts.extend(
                old.cuts[bisect_left(old.cuts, cursor) : bisect_left(old.cuts, stop)]
            )
            cursor = stop
            if cursor == span.end:
                break
        if cursor < span.end:
            cuts.extend(extend(video, Frames(cursor, span.end)))
        return CheckedRegion(video.film.source, version, settings, span, tuple(cuts))

    # @requirement REQ-CACHE-002
    # @requirement REQ-CACHE-006
    def read(
        video: AdmittedVideo, positions: list[int], long_side: int
    ) -> Iterator[tuple[Image, bytes]]:
        nonlocal reused
        transform = Transform(long_side)
        ready: dict[int, tuple[Image, bytes]] = {}
        needed = []
        for frame in positions:
            checkpoint()
            data = cache.png(frame, transform)
            if data is None:
                needed.append(frame)
            else:
                ready[frame] = shots._image(frame, data), data
                reused += 1
        if needed:
            for image, pixels in shots._images(video, needed, long_side, checkpoint):
                shots._check_film(film, video)
                cache.put_png(video.film, image, transform, pixels)
                ready[image.frame] = image, pixels
        for frame in positions:
            yield ready[frame]

    search, coverage = shots._search(
        film,
        opened.draft.radius_seconds,
        analysis,
        video,
        phrases,
        detect,
        read,
        checkpoint,
    )
    return WindowResult(search, coverage, tuple(missing), reused)
