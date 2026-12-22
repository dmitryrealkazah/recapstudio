"""Один сеанс на сборку после допуска видео."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256

from backend.cache.files import CacheReport, Files, cache_size, clear_cache
from backend.contracts import (
    CheckedRegion,
    Frames,
    Image,
    Match,
    QwenInput,
    Selection,
    Sequence,
)
from backend.project import AdmittedVideo, Film, ProjectFile, inspect_film

__all__ = ["Cache", "CacheReport", "Transform", "cache_size", "clear_cache"]

type Settings = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Transform:
    long_side_px: int
    version: str = "rgb24-png-v1"


def _json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, default=str).encode()


def _frames(span: Frames, count: int) -> None:
    if type(span.start) is not int or type(span.end) is not int or span.end > count:
        raise ValueError(f"Недопустимый интервал: {span}")


def _validate(query: QwenInput, result: Selection, count: int) -> None:
    positions = {}
    images: dict[str, Image] = {}
    for candidate in query.candidates:
        _frames(candidate.available, count)
        frames = set()
        for image in candidate.images:
            if (
                not candidate.available.start <= image.frame < candidate.available.end
                or images.setdefault(image.image_id, image) != image
            ):
                raise ValueError("Неверная привязка изображения")
            frames.add(image.frame)
        if not frames or candidate.candidate_id in positions:
            raise ValueError("Нет изображений или повторный ID кандидата")
        positions[candidate.candidate_id] = frames
    matched = set()
    for match in result.matches:
        _frames(match.core, count)
        points = positions.get(match.candidate_id, set())
        if (
            match.core.start not in points
            or match.core.end - 1 not in points
            or match.role not in ("direct", "reaction", "context")
            or match.identity not in ("supported", "uncertain", "irrelevant")
            or not isinstance(match.evidence, str)
        ):
            raise ValueError("Неверная оценка или границы ядра")
        matched.add(match.candidate_id)
    for sequence in result.sequences:
        ids = sequence.candidate_ids
        if (
            len(set(ids)) < 2
            or not matched.issuperset(ids)
            or not isinstance(sequence.reason, str)
        ):
            raise ValueError("Неверная последовательность")


class Cache:
    # @requirement REQ-CACHE-003
    def __init__(self, project: ProjectFile, video: AdmittedVideo):
        film = project.draft.film
        if film is None or inspect_film(film) != video.film:
            raise ValueError("Нужно заново проверить допуск фильма")
        self._files = Files(project)
        self._files.index()
        self._source = video.film.source
        self._count = len(video.pts)
        self._film = video.film
        self._film_key = _json(asdict(video.film))

    def _key(self, kind: str, inputs: object) -> str:
        return kind + "-" + sha256(self._film_key + _json(inputs)).hexdigest()

    def _region_key(self, region: CheckedRegion) -> str:
        span = region.frames
        _frames(span, self._count)
        if (
            region.source != self._source
            or any(
                type(i) is not int or not max(1, span.start) <= i < span.end
                for i in region.cuts
            )
            or tuple(sorted(set(region.cuts))) != region.cuts
        ):
            raise ValueError("Неверный источник или позиции склеек")
        return self._key(
            "cuts", (region.detector_version, region.detector_settings, asdict(span))
        )

    # @requirement REQ-CACHE-002
    def put_region(self, region: CheckedRegion) -> None:
        self._files.put(
            self._region_key(region), _json((asdict(region.frames), region.cuts))
        )

    def regions(self, version: str, settings: Settings) -> tuple[CheckedRegion, ...]:
        found = []
        for key in self._files.keys("cuts"):
            raw = self._files.get(key)
            if raw is None:
                continue
            try:
                span, cuts = json.loads(raw)
                region = CheckedRegion(
                    self._source, version, settings, Frames(**span), tuple(cuts)
                )
                if key == self._region_key(region):
                    found.append(region)
            except (TypeError, ValueError, RecursionError):
                continue
        return tuple(sorted(found, key=lambda r: (r.frames.start, r.frames.end)))

    def _png_key(self, frame: int, transform: Transform) -> str:
        if not 0 <= frame < self._count or transform.long_side_px <= 0:
            raise ValueError("Неверная позиция или размер изображения")
        return self._key("png", (frame, asdict(transform)))

    # @requirement REQ-CACHE-002
    def put_png(
        self, film: Film, image: Image, transform: Transform, data: bytes
    ) -> None:
        if film != self._film:
            raise ValueError("Другой источник изображения")
        if (
            not data.startswith(b"\x89PNG\r\n\x1a\n")
            or not data.endswith(b"IEND\xaeB`\x82")
            or sha256(data).hexdigest() != image.sha256
        ):
            raise ValueError("Изображение не совпадает с результатом декодирования")
        self._files.put(self._png_key(image.frame, transform), data)

    def png(self, frame: int, transform: Transform) -> bytes | None:
        return self._files.get(self._png_key(frame, transform))

    def _selection_key(self, query: QwenInput) -> str:
        if query.source != self._source:
            raise ValueError("Другой источник запроса")
        return self._key("selection", asdict(query))

    # @requirement REQ-CACHE-002
    def put_selection(self, query: QwenInput, result: Selection) -> None:
        _validate(query, result, self._count)
        self._files.put(self._selection_key(query), _json(asdict(result)))

    def selection(self, query: QwenInput) -> Selection | None:
        raw = self._files.get(self._selection_key(query))
        if raw is None:
            return None
        try:
            data = json.loads(raw)
            matches = []
            for item in data["matches"]:
                core = Frames(**item.pop("core"))
                matches.append(Match(core=core, **item))
            sequences = tuple(
                Sequence(tuple(item["candidate_ids"]), item["reason"])
                for item in data["sequences"]
            )
            result = Selection(tuple(matches), sequences)
            _validate(query, result, self._count)
            return result if _json(asdict(result)) == raw else None
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            return None
