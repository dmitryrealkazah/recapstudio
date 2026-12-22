"""Совместный выбор исходных интервалов и размещение на V1."""

from dataclasses import dataclass
from fractions import Fraction
from threading import Event

from backend.contracts import Frames, Issue, Placement
from backend.edit.variants import PhraseVariants

from ._solver import choose


@dataclass(frozen=True)
class Allocation:
    placements: tuple[Placement, ...]
    issues: tuple[Issue, ...]


def _reason(row: PhraseVariants, covered: int) -> str:
    if row.empty_reason:
        return {
            "no_candidates": "В окне нет доступного видео",
            "no_match": "Нет смыслового совпадения",
            "core_too_long": "Подходящие моменты не помещаются целиком",
        }[row.empty_reason]
    if covered < row.max_coverage:
        return "Конфликт с другой репликой"
    return "Не хватает длины подходящих фрагментов"


def allocate(
    rows: tuple[PhraseVariants, ...],
    source_fps: Fraction,
    *,
    stop: Event | None = None,
    previous: Allocation | None = None,
) -> Allocation:
    if source_fps <= 0:
        raise ValueError("Нужна положительная частота фильма")
    placements, issues = [], []
    selected = choose(
        rows, source_fps, stop=stop, prior=previous.placements if previous else ()
    )
    shift = 0
    # @requirement REQ-EDIT-009
    for row in rows:
        interval = row.interval
        pid = interval.phrase_id
        start = cursor = interval.start_frame + shift
        end = interval.end_frame + shift
        for fragment, source in selected.get(pid, ()):
            # @requirement REQ-EDIT-003
            timeline = Frames(cursor, cursor + (source.end - source.start))
            c = fragment.candidate
            placements.append(
                Placement(pid, c.candidate_id, c.shot_id, source, timeline)
            )
            match = fragment.match
            if match.identity == "uncertain":
                issues.append(Issue("identity", pid, timeline, match.evidence))
            cursor = timeline.end
        # @requirement REQ-EDIT-005
        if cursor < end:
            gap = Frames(cursor, end)
            issues.append(Issue("gap", pid, gap, _reason(row, cursor - start)))
        # @requirement REQ-SUB-010
        elif cursor > end:
            shift += cursor - end
    return Allocation(tuple(placements), tuple(issues))
