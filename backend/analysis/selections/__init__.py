"""Повторное использование полных оценок реплик."""

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, replace
from hashlib import sha256

from backend.cache import Cache
from backend.contracts import (
    Candidate,
    Frames,
    Match,
    Phrase,
    PromptLine,
    QwenInput,
    Runtime,
    Selection,
    Sequence,
)
from backend.project import AdmittedVideo, ProjectFile
from backend.shots import ShotSearch

type Evaluate = Callable[[QwenInput, Mapping[str, bytes]], Selection]
type OpenSession = Callable[[], AbstractContextManager[Evaluate]]


@dataclass(frozen=True)
class RequestSpec:
    batching_version: str
    batching_parameters: tuple[tuple[str, str], ...]
    instruction: str
    response_schema_json: str


@dataclass(frozen=True)
class SelectionResult:
    selections: dict[str, Selection]
    reused: int
    evaluated: int
    skipped: tuple[str, ...]


# @requirement REQ-CACHE-006
def _visual_input(
    candidates: tuple[Candidate, ...], search: ShotSearch, count: int
) -> tuple[tuple[Candidate, ...], dict[str, bytes]]:
    local = []
    png = {}
    seen = set()
    for i, candidate in enumerate(candidates):
        span = candidate.available
        if (
            candidate.candidate_id in seen
            or not candidate.images
            or type(span.start) is not int
            or type(span.end) is not int
            or span.end > count
        ):
            raise ValueError("Неверный кандидат или повторный ID")
        seen.add(candidate.candidate_id)
        for image in candidate.images:
            data = search.png.get(image.image_id)
            if (
                type(image.frame) is not int
                or not span.start <= image.frame < span.end
                or image.image_id in png
                or not isinstance(data, bytes)
                or sha256(data).hexdigest() != image.sha256
            ):
                raise ValueError(f"Неверное изображение: {image.image_id}")
            png[image.image_id] = data
        # У T05 внутри окна один кандидат на план. Начало плана за
        # краем окна может сдвинуться из-за другой строки.
        local.append(replace(candidate, candidate_id=f"c{i}", shot_id=f"s{i}"))
    return tuple(local), png


# @requirement REQ-SEL-003
def _structured(result: Selection) -> bool:
    # T15 проверяет значения полей, ссылки и опорные кадры до записи.
    return (
        isinstance(result, Selection)
        and isinstance(result.matches, tuple)
        and isinstance(result.sequences, tuple)
        and all(
            isinstance(m, Match) and isinstance(m.core, Frames) for m in result.matches
        )
        and len({m.candidate_id for m in result.matches}) == len(result.matches)
        and all(
            isinstance(s, Sequence)
            and isinstance(s.candidate_ids, tuple)
            and len(set(s.candidate_ids)) == len(s.candidate_ids)
            for s in result.sequences
        )
    )


def _restore(
    result: Selection, local: tuple[Candidate, ...], current: tuple[Candidate, ...]
) -> Selection:
    ids = {a.candidate_id: b.candidate_id for a, b in zip(local, current, strict=True)}
    return Selection(
        tuple(replace(m, candidate_id=ids[m.candidate_id]) for m in result.matches),
        tuple(
            replace(s, candidate_ids=tuple(ids[k] for k in s.candidate_ids))
            for s in result.sequences
        ),
    )


def select(
    opened: ProjectFile,
    video: AdmittedVideo,
    phrases: tuple[Phrase, ...],
    search: ShotSearch,
    runtime: Runtime,
    spec: RequestSpec,
    open_session: OpenSession,
) -> SelectionResult:
    settings = opened.draft.require_project().analysis
    if runtime.model != settings.model:
        raise ValueError("Модель не совпадает с настройками проекта")
    if len(search.candidates) != len(phrases) or search.candidates.keys() != {
        p.phrase_id for p in phrases
    }:
        raise ValueError("Набор реплик не совпадает с результатом поиска")
    source = video.film.source
    if any(r.source != source for r in search.regions):
        raise ValueError("Поиск выполнен для другого фильма")
    cache = Cache(opened, video)
    lines = [PromptLine(p.text, p.anchor_ms) for p in phrases]
    selections = {}
    skipped = []
    reused = evaluated = 0
    evaluate = None
    with ExitStack() as stack:
        for i, phrase in enumerate(phrases):
            pid = phrase.phrase_id
            current = search.candidates[pid]
            if not current:
                skipped.append(pid)
                continue
            local, png = _visual_input(current, search, len(video.pts))
            # @requirement REQ-CACHE-005
            query = QwenInput(
                source,
                lines[i],
                lines[i - 1] if i else None,
                lines[i + 1] if i + 1 < len(lines) else None,
                local,
                runtime,
                settings,
                spec.batching_version,
                spec.batching_parameters,
                spec.instruction,
                spec.response_schema_json,
            )
            # @requirement REQ-CACHE-004
            result = cache.selection(query)
            if result is not None and _structured(result):
                reused += 1
            else:
                if evaluate is None:
                    evaluate = stack.enter_context(open_session())
                result = evaluate(query, png)
                if not _structured(result):
                    raise ValueError(
                        f"{pid}: ожидалась полная структурированная оценка"
                    )
                # @requirement REQ-CACHE-002
                # @requirement REQ-CACHE-007
                cache.put_selection(query, result)
                evaluated += 1
            selections[pid] = _restore(result, local, current)
    return SelectionResult(selections, reused, evaluated, tuple(skipped))
