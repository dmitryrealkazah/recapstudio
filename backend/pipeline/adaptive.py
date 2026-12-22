"""Поиск и совместное распределение до сокращения субтитров."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Event

from backend.analysis.selections import SelectionResult
from backend.contracts import (
    Candidate,
    CheckedRegion,
    Phrase,
    PhraseInterval,
    Selection,
)
from backend.edit.adaptive import extend
from backend.edit.allocation import Allocation, allocate
from backend.edit.variants import variants_for_intervals
from backend.project import AdmittedVideo, ProjectFile
from backend.script import TextPhrase

type Script = tuple[Phrase, ...] | tuple[TextPhrase, ...]
type Analyze = Callable[
    [ProjectFile, Script, Script], tuple[SelectionResult, tuple[CheckedRegion, ...]]
]


@dataclass(frozen=True)
class SearchResult:
    allocation: Allocation
    candidates: dict[str, tuple[Candidate, ...]]
    selections: dict[str, Selection]
    reused: int
    passes: tuple[tuple[int, int], ...]


# @requirement REQ-SEL-009
def search[P: (Phrase, TextPhrase)](
    opened: ProjectFile,
    video: AdmittedVideo,
    script: tuple[P, ...],
    intervals: tuple[PhraseInterval, ...],
    analyze: Analyze,
    stop: Event,
) -> SearchResult:
    def at(radius: int) -> ProjectFile:
        local = replace(opened.draft, radius_seconds=radius, adaptive_search=False)
        return replace(opened, draft=local)

    adaptive = opened.draft.adaptive_search
    passes = [(15, len(script))] if adaptive else []
    initial, regions = analyze(at(15) if adaptive else opened, script, script)
    candidates, selections = initial.candidates, initial.selections
    reused = initial.reused
    rows = variants_for_intervals(script, intervals, candidates, selections)
    fps = video.film.source.fps
    allocation = allocate(rows, fps, stop=stop)
    for radius in (30, 60, 120) if adaptive else ():
        if stop.is_set():
            raise InterruptedError("Сборка остановлена")
        gaps = {i.phrase_id for i in allocation.issues if i.kind == "gap"}
        if not gaps:
            break
        pending = tuple(p for p in script if p.phrase_id in gaps)
        current, added = analyze(at(radius), pending, script)
        passes.append((radius, len(pending)))
        regions += added
        reused += current.reused
        rows, candidates, selections = extend(
            rows,
            allocation,
            candidates,
            selections,
            current.candidates,
            current.selections,
            regions,
        )
        # @requirement REQ-EDIT-007
        allocation = allocate(rows, fps, stop=stop, previous=allocation)
    return SearchResult(allocation, candidates, selections, reused, tuple(passes))
