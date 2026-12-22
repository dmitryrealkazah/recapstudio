"""Подготовка следующего распределения после расширения окон с пробелами."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace

from backend.contracts import Candidate, CheckedRegion, Placement, Selection
from backend.edit.allocation import Allocation
from backend.edit.variants import (
    Fragment,
    PhraseVariants,
    Variant,
    variants_for_interval,
)

type Candidates = dict[str, tuple[Candidate, ...]]
type Selections = dict[str, Selection]


# @requirement REQ-EDIT-010
def _shot_starts(regions: tuple[CheckedRegion, ...]) -> list[int]:
    starts: set[int] = set()
    end = -1
    for region in sorted(regions, key=lambda r: r.frames.start):
        # При касании проверенных участков новый план начинается только со склейки.
        if region.frames.start > end:
            starts.add(region.frames.start)
        starts.update(region.cuts)
        end = max(end, region.frames.end)
    return sorted(starts)


def _identify(candidate: Candidate, starts: list[int]) -> Candidate:
    span = candidate.available
    index = bisect_right(starts, span.start)
    if not index or (index < len(starts) and starts[index] < span.end):
        raise ValueError(
            f"Кандидат не соответствует карте планов: {candidate.candidate_id}"
        )
    return replace(candidate, shot_id=f"s{starts[index - 1]}")


def _rename(
    shots: tuple[Candidate, ...], selection: Selection, reserved: set[str]
) -> tuple[tuple[Candidate, ...], Selection]:
    ids = {c.candidate_id for c in shots}
    renamed = {}
    for cid in sorted(ids & reserved):
        new = cid
        while new in ids or new in reserved:
            new += "+"
        renamed[cid] = new
        ids.add(new)

    def name(cid: str) -> str:
        return renamed.get(cid, cid)

    return (
        tuple(replace(c, candidate_id=name(c.candidate_id)) for c in shots),
        Selection(
            tuple(
                replace(m, candidate_id=name(m.candidate_id)) for m in selection.matches
            ),
            tuple(
                replace(s, candidate_ids=tuple(map(name, s.candidate_ids)))
                for s in selection.sequences
            ),
        ),
    )


def _keep(
    placements: list[Placement],
    candidates: tuple[Candidate, ...],
    selection: Selection,
    starts: list[int],
) -> tuple[Variant, tuple[Candidate, ...], Selection]:
    by_id = {c.candidate_id: c for c in candidates}
    matches = {m.candidate_id: m for m in selection.matches}
    order = tuple(p.candidate_id for p in placements)
    shots = tuple(_identify(by_id[cid], starts) for cid in order)
    selected = Selection(
        tuple(matches[cid] for cid in order),
        tuple(s for s in selection.sequences if s.candidate_ids == order),
    )
    if len(order) > 1 and not selected.sequences:
        raise ValueError("Прежний порядок планов не подтверждён")
    fragments = tuple(
        Fragment(
            replace(c, available=p.source),
            matches[p.candidate_id],
            p.source.end - p.source.start,
        )
        for c, p in zip(shots, placements, strict=True)
    )
    length = sum(f.max_frames for f in fragments)
    return Variant(fragments, length, length), shots, selected


# @requirement REQ-SEL-009
def extend(
    rows: tuple[PhraseVariants, ...],
    previous: Allocation,
    old_candidates: Candidates,
    old_selections: Selections,
    current_candidates: Candidates,
    current_selections: Selections,
    regions: tuple[CheckedRegion, ...],
) -> tuple[tuple[PhraseVariants, ...], Candidates, Selections]:
    gaps = {i.phrase_id for i in previous.issues if i.kind == "gap"}
    if current_candidates.keys() != gaps or current_selections.keys() != {
        pid for pid, shots in current_candidates.items() if shots
    }:
        raise ValueError(
            "Новый поиск и выбор должны соответствовать репликам с пробелами"
        )
    placed = defaultdict[str, list[Placement]](list)
    for p in previous.placements:
        placed[p.phrase_id].append(p)

    starts = _shot_starts(regions)
    updated = []
    candidates: Candidates = {}
    selections: Selections = {}
    for row in rows:
        pid = row.interval.phrase_id
        shots = tuple(_identify(c, starts) for c in current_candidates.get(pid, ()))
        selected = current_selections.get(pid, Selection((), ()))
        if pid in gaps or not placed[pid]:
            reserved = {p.candidate_id for p in placed[pid]}
            if reserved:
                shots, selected = _rename(shots, selected, reserved)
            row = variants_for_interval(
                row.interval,
                row.anchor_ms,
                shots,
                selected,
                allow_extension=row.allow_extension,
            )
        if placed[pid]:
            keep, old, approved = _keep(
                placed[pid], old_candidates[pid], old_selections[pid], starts
            )
            # Не передаём старые ядра в T13: их нельзя комбинировать с новыми.
            variants = row.variants if pid in gaps else ()
            row = replace(row, variants=(*variants, keep), empty_reason=None)
            shots = old + shots
            selected = Selection(
                approved.matches + selected.matches,
                approved.sequences + selected.sequences,
            )
        updated.append(row)
        candidates[pid] = shots
        if shots:
            selections[pid] = selected
    return tuple(updated), candidates, selections
