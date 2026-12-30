"""Поиск исходных планов и выборка изображений для реплик."""

import os
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from backend.contracts import (
    AnalysisSettings,
    Candidate,
    CheckedRegion,
    Frames,
    Image,
    Phrase,
    Project,
)
from backend.project import AdmittedVideo, validate_settings
from backend.script import TextPhrase
from backend.shots.decode import decode


def _noop() -> None:
    pass


@dataclass(frozen=True)
class ShotSearch:
    regions: tuple[CheckedRegion, ...]
    candidates: dict[str, tuple[Candidate, ...]]
    png: dict[str, bytes]


# @requirement REQ-TEXT-001
def _tick(video: AdmittedVideo, seconds: Fraction) -> Fraction:
    return video.pts[0] + seconds / video.film.source.time_base


def _frames(video: AdmittedVideo, left: Fraction, right: Fraction) -> Frames | None:
    start = bisect_left(video.pts, _tick(video, left))
    end = (
        len(video.pts)
        if right >= video.duration_seconds
        else bisect_right(video.pts, _tick(video, right)) - 1
    )
    return Frames(start, end) if start < end else None


# @requirement REQ-SEL-004
def _windows(
    video: AdmittedVideo, phrases: tuple[Phrase | TextPhrase, ...], radius: Fraction
) -> list[tuple[Fraction, Fraction, list[Phrase | TextPhrase]]]:
    groups: list[tuple[Fraction, Fraction, list[Phrase | TextPhrase]]] = []
    for phrase in sorted(phrases, key=lambda p: p.anchor_ms):
        anchor = Fraction(phrase.anchor_ms, 1000)
        if not 0 <= anchor < video.duration_seconds:
            raise ValueError(f"{phrase.phrase_id}: ориентир вне фильма")
        left, right = anchor - radius, anchor + radius
        if groups and left <= groups[-1][1]:
            left, _, members = groups.pop()
            members.append(phrase)
        else:
            members = [phrase]
        groups.append((left, right, members))
    return groups


def _difference(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


_THRESHOLD, _FLASH_RISE, _RETURN_LIMIT = 40, 100, 8
DETECTOR_VERSION = "rgb-area-32x18-v2"
DETECTOR_SETTINGS = (
    ("mean_abs", str(_THRESHOLD)),
    ("flash_rise", str(_FLASH_RISE)),
    ("return_limit", str(_RETURN_LIMIT)),
)


def _detect(
    video: AdmittedVideo,
    frames: Frames,
    checkpoint: Callable[[], None] = _noop,
    *,
    observe: Callable[[int, bytes, bytes], None] | None = None,
) -> CheckedRegion:
    before = previous = None
    cuts: list[int] = []
    # Склейка i может быть как выходом из вспышки i-1, так и входом в неё.
    context = range(max(0, frames.start - 2), min(len(video.pts), frames.end + 1))
    decoded = (
        decode(video, context)
        if checkpoint is _noop
        else decode(video, context, checkpoint=checkpoint)
    )
    with closing(decoded):
        for index, rgb in decoded:
            checkpoint()
            if observe is not None and previous is not None:
                observe(index, previous, rgb)
            if previous is not None and _difference(previous, rgb) >= _THRESHOLD:
                if (
                    before is not None
                    and cuts
                    and cuts[-1] == index - 1
                    and _difference(before, rgb) <= _RETURN_LIMIT
                    and all(
                        sum(previous[c::3]) - max(sum(before[c::3]), sum(rgb[c::3]))
                        >= _FLASH_RISE * (len(rgb) // 3)
                        for c in range(3)
                    )
                ):
                    cuts.pop()
                else:
                    cuts.append(index)
            before, previous = previous, rgb
    return CheckedRegion(
        video.film.source,
        DETECTOR_VERSION,
        DETECTOR_SETTINGS,
        frames,
        tuple(i for i in cuts if frames.start <= i < frames.end),
    )


def _sample(span: Frames, anchor: int, limit: int) -> list[int]:
    first, last = span.start, span.end - 1
    count = min(limit, last - first + 1)
    if count == 1:
        return [min(last, max(first, anchor))]
    points = [first + i * (last - first) // (count - 1) for i in range(count)]
    if count > 2 and first < anchor < last:
        nearest = min(range(1, count - 1), key=lambda i: abs(points[i] - anchor))
        points[nearest] = anchor
    return points


# @requirement REQ-MDL-004
def _dense(span: Frames, limit: int) -> list[int]:
    # S02: делим только выборку, не сам план. На коротких частях
    # совпадающие центры дают по одному изображению каждого кадра.
    length = span.end - span.start
    parts = (length + 70) // 71
    points: list[int] = []
    start = span.start
    for j in range(1, parts + 1):
        end = span.start + j * length // parts
        count = min(limit, end - start)
        points.extend(
            start + (2 * i + 1) * (end - start) // (2 * count) for i in range(count)
        )
        start = end
    return points


# @requirement REQ-SEL-001
def _parts(
    region: CheckedRegion, available: Frames, anchor: int
) -> list[tuple[str, Frames]]:
    cuts = region.cuts
    lo = bisect_right(cuts, available.start)
    hi = bisect_left(cuts, available.end)
    first = cuts[lo - 1] if lo else region.frames.start
    bounds = [available.start, *cuts[lo:hi], available.end]
    parts = [
        (f"s{first if i == 0 else start}", Frames(start, bounds[i + 1]))
        for i, start in enumerate(bounds[:-1])
    ]
    center = min(len(parts) - 1, max(0, bisect_right(bounds, anchor) - 1))
    return [parts[i] for i in sorted(range(len(parts)), key=lambda i: abs(i - center))]


def _check_film(film: Path, video: AdmittedVideo) -> None:
    source = video.film.source
    path = film.resolve(strict=True)
    stat = path.stat()
    if (
        os.path.normcase(str(path)) != source.normalized_path
        or stat.st_size != source.size_bytes
        or stat.st_mtime_ns != source.mtime_ns
    ):
        raise ValueError("Фильм не совпадает с допущенным видео")


def find_shots(
    project: Project, video: AdmittedVideo, phrases: tuple[Phrase, ...]
) -> ShotSearch:
    validate_settings(project.analysis, for_search=True)
    return _search(
        project.film,
        project.radius_seconds,
        project.analysis,
        video,
        phrases,
        _detect,
        _images,
    )[0]


def _image(frame: int, data: bytes) -> Image:
    return Image(f"f{frame}", frame, sha256(data).hexdigest())


def _images(
    video: AdmittedVideo,
    positions: list[int],
    long_side: int,
    checkpoint: Callable[[], None] = _noop,
) -> Iterator[tuple[Image, bytes]]:
    decoded = (
        decode(video, positions, long_side)
        if checkpoint is _noop
        else decode(video, positions, long_side, checkpoint=checkpoint)
    )
    with closing(decoded):
        for frame, data in decoded:
            checkpoint()
            yield _image(frame, data), data


def _search(
    film: Path,
    radius_seconds: float,
    settings: AnalysisSettings,
    video: AdmittedVideo,
    phrases: tuple[Phrase | TextPhrase, ...],
    detect: Callable[[AdmittedVideo, Frames], CheckedRegion],
    read: Callable[[AdmittedVideo, list[int], int], Iterator[tuple[Image, bytes]]],
    checkpoint: Callable[[], None] = _noop,
) -> tuple[ShotSearch, Fraction]:
    radius = Fraction(str(radius_seconds))
    if radius <= 0:
        raise ValueError("Нужен положительный radius_seconds")
    candidates: dict[str, tuple[Candidate, ...]] = {p.phrase_id: () for p in phrases}
    if len(candidates) != len(phrases):
        raise ValueError("Повторный ID реплики")
    _check_film(film, video)
    regions = []
    png = {}
    duration = video.duration_seconds
    covered = Fraction(0)
    for left, right, members in _windows(video, phrases, radius):
        checkpoint()
        # @requirement REQ-CACHE-001
        covered += min(right, duration) - max(left, Fraction(0))
        union = _frames(video, left, right)
        if union is None:
            continue
        region = detect(video, union)
        regions.append(region)
        requests: dict[str, list[tuple[str, Frames, list[int]]]] = {}
        positions: set[int] = set()
        for phrase in members:
            checkpoint()
            t = Fraction(phrase.anchor_ms, 1000)
            available = _frames(video, t - radius, t + radius)
            if available is None:
                continue
            anchor = bisect_right(video.pts, _tick(video, t)) - 1
            requests[phrase.phrase_id] = []
            for shot, span in _parts(region, available, anchor):
                samples = (
                    _dense(span, settings.images_per_shot)
                    if settings.sampling == "dense"
                    else _sample(span, anchor, settings.images_per_shot)
                )
                requests[phrase.phrase_id].append((shot, span, samples))
                positions.update(samples)
        if not positions:
            continue
        images = {}
        for image, data in read(video, sorted(positions), settings.image_long_side_px):
            images[image.frame] = image
            png[image.image_id] = data
        for pid, shots in requests.items():
            candidates[pid] = tuple(
                Candidate(
                    f"{pid}:{shot}", shot, span, tuple(images[i] for i in samples)
                )
                for shot, span, samples in shots
            )
    checkpoint()
    _check_film(film, video)
    return ShotSearch(tuple(regions), candidates, png), covered / duration
