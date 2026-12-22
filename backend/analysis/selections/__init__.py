"""Повторное использование полных оценок реплик."""

from collections import Counter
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
from backend.script import TextPhrase
from backend.shots import ShotSearch

type Evaluate = Callable[[QwenInput, Mapping[str, bytes]], Selection]
type Expand = Callable[[QwenInput, Mapping[str, bytes]], tuple[Candidate, ...]]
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
    candidates: dict[str, tuple[Candidate, ...]]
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


def _global_parts(
    local: tuple[Candidate, ...],
    current: tuple[Candidate, ...],
    parts: tuple[Candidate, ...],
) -> tuple[Candidate, ...]:
    # T20 сохраняет план и доступный интервал. Кадр на стыке пакетов
    # может входить в обе альтернативы, поэтому сопоставляем по shot_id.
    originals = {a.shot_id: b for a, b in zip(local, current, strict=True)}
    counts = Counter(p.shot_id for p in parts)
    part_ids = {p.candidate_id for p in parts}
    if counts.keys() != originals.keys() or len(part_ids) != len(parts):
        raise ValueError("Разбиение изменило набор планов или повторило ID")
    restored = []
    for part in parts:
        original = originals[part.shot_id]
        if (
            part.available != original.available
            or not part.images
            or not set(part.images).issubset(original.images)
        ):
            raise ValueError("Часть не соответствует исходному кандидату")
        cid = original.candidate_id
        if counts[part.shot_id] > 1:
            cid = f"{cid}:{part.candidate_id}"
        restored.append(replace(part, candidate_id=cid, shot_id=original.shot_id))
    return tuple(restored)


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
    phrases: tuple[TextPhrase, ...] | tuple[Phrase, ...],
    search: ShotSearch,
    runtime: Runtime,
    spec: RequestSpec,
    open_session: OpenSession,
    *,
    script: tuple[TextPhrase, ...] | tuple[Phrase, ...] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    expand: Expand | None = None,
) -> SelectionResult:
    # @requirement REQ-PRJ-006
    settings = opened.draft.require_analysis()
    if runtime.model != settings.model:
        raise ValueError("Модель не совпадает с настройками проекта")
    ids = [p.phrase_id for p in phrases]
    if len(search.candidates) != len(ids) or search.candidates.keys() != set(ids):
        raise ValueError("Набор реплик не совпадает с результатом поиска")
    source = video.film.source
    if any(r.source != source for r in search.regions):
        raise ValueError("Поиск выполнен для другого фильма")
    cache = Cache(opened, video)
    # @requirement REQ-SEL-009
    # @requirement REQ-CACHE-006
    context: tuple[Phrase | TextPhrase, ...] = phrases if script is None else script
    positions = {p.phrase_id: i for i, p in enumerate(context)}
    lines = [PromptLine(p.text, p.anchor_ms) for p in context]
    selections = {}
    candidates = {}
    skipped = []
    reused = evaluated = 0
    evaluate = None
    with ExitStack() as stack:
        for current_number, pid in enumerate(ids, 1):
            # @requirement REQ-RUN-002
            # @requirement REQ-RUN-003
            if progress is not None:
                progress(current_number, len(phrases), pid)
            current = search.candidates[pid]
            candidates[pid] = current
            if not current:
                skipped.append(pid)
                continue
            local, png = _visual_input(current, search, len(video.pts))
            i = positions[pid]
            # @requirement REQ-CACHE-005
            original = QwenInput(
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
            query = original
            if expand is not None:
                parts = expand(original, png)
                candidates[pid] = _global_parts(local, current, parts)
                query = replace(original, candidates=parts)
            # @requirement REQ-CACHE-004
            result = cache.selection(query)
            if result is not None and _structured(result):
                reused += 1
            else:
                if evaluate is None:
                    evaluate = stack.enter_context(open_session())
                result = evaluate(original, png)
                if not _structured(result):
                    raise ValueError(
                        f"{pid}: ожидалась полная структурированная оценка"
                    )
                # @requirement REQ-CACHE-002
                # @requirement REQ-CACHE-007
                cache.put_selection(query, result)
                evaluated += 1
            selections[pid] = _restore(result, query.candidates, candidates[pid])
    return SelectionResult(selections, candidates, reused, evaluated, tuple(skipped))
