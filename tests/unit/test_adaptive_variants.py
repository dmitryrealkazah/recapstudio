from dataclasses import replace
from fractions import Fraction

import pytest

from backend.contracts import (
    Candidate,
    CheckedRegion,
    Frames,
    Image,
    Match,
    PhraseInterval,
    Selection,
    Sequence,
    Source,
)
from backend.edit.adaptive import extend
from backend.edit.allocation import allocate
from backend.edit.assembly import assemble_video
from backend.edit.variants import variants_for_interval

FPS = Fraction(25)
FILM = Source("film", 1, 0, 0, "h264", 16, 16, 1 / FPS, 0, 100, FPS)


def region(start: int, end: int, *cuts: int) -> CheckedRegion:
    return CheckedRegion(FILM, "v1", (), Frames(start, end), cuts)


def shot(cid: str, start: int, end: int) -> Candidate:
    return Candidate(cid, f"s{start}", Frames(start, end), (Image(cid, start, ""),))


def match(c: Candidate) -> Match:
    core = Frames(c.available.start, c.available.start + 1)
    return Match(c.candidate_id, core, "direct", "supported", "действие")


# @verifies REQ-SEL-009
def test_retain_only_selected_order_and_rename_new_sequence_across_passes() -> None:
    interval = PhraseInterval("a", 0, 8)
    a, b, unused = shot("a", 10, 12), shot("b", 20, 22), shot("x", 30, 31)
    order = Sequence(("b", "a"), "событие и причина")
    old = (a, b, unused)
    approved = Selection(tuple(map(match, old)), (order, Sequence(("x", "a"), "иной")))
    rows = (variants_for_interval(interval, 500, old, approved),)
    previous = allocate(rows, FPS)
    assert tuple(p.source for p in previous.placements) == (b.available, a.available)

    fresh = (shot("a", 10, 13), shot("b", 20, 23), shot("a+", 40, 41))
    new = Selection(tuple(map(match, fresh)), (Sequence(("a", "b"), "хронология"),))
    regions = (region(10, 31, 20, 30), region(5, 50, 20, 30, 40))
    updated, candidates, selections = extend(
        rows, previous, {"a": old}, {"a": approved}, {"a": fresh}, {"a": new}, regions
    )
    variants = updated[0].variants
    assert len(variants) == 6  # пустой, три одиночных, новый порядок и сохранённый
    assert not variants[0].fragments
    keep = variants[-1]
    assert keep.min_frames == keep.max_frames == 4
    assert tuple(f.match for f in keep.fragments) == (match(b), match(a))
    assert selections["a"].sequences[0] == order
    ids = tuple(c.candidate_id for c in candidates["a"])
    assert len(set(ids)) == len(ids) == 5 and "x" not in ids
    assert selections["a"].sequences[1].candidate_ids == ids[2:4]
    improved = allocate(updated, FPS, previous=previous)
    assert tuple(p.candidate_id for p in improved.placements) == ids[2:4]
    assert improved.placements[-1].timeline.end == 6

    # На следующем проходе нет кандидатов: остаётся только улучшенный выбор.
    final, candidates, selections = extend(
        updated, improved, candidates, selections, {"a": ()}, {}, regions
    )
    assert len(final[0].variants) == 2
    assert len(candidates["a"]) == 2
    retained = allocate(final, FPS, previous=improved)
    assert retained.placements == improved.placements
    clips, _ = assemble_video(
        (interval,), retained.placements, candidates, selections, retained.issues
    )
    assert tuple(c.source for c in clips) == (Frames(10, 13), Frames(20, 23))


# @verifies REQ-EDIT-010
# @verifies REQ-SEL-009
@pytest.mark.parametrize("cut", [False, True])
def test_touching_regions_across_full_and_empty_rows(cut: bool) -> None:
    first, second = PhraseInterval("z", 0, 3), PhraseInterval("a", 3, 5)
    left = Candidate("old", "s6", Frames(6, 10), (Image("end", 9, ""),))
    right = shot("new", 10, 12)
    chosen = Selection((replace(match(left), core=Frames(9, 10)),), ())
    rows = (
        variants_for_interval(first, 350, (left,), chosen),
        variants_for_interval(second, 400, (), Selection((), ())),
    )
    previous = allocate(rows, FPS)
    regions = (
        region(6, 10),
        region(10, 12, 10) if cut else region(10, 12),
        region(5, 9),
    )
    updated, candidates, selections = extend(
        rows,
        previous,
        {"z": (left,), "a": ()},
        {"z": chosen},
        {"a": (right,)},
        {"a": Selection((match(right),), ())},
        regions,
    )
    assert tuple(r.interval for r in updated) == (first, second)
    assert len(updated[0].variants) == 1
    assert len(updated[1].variants) == 2
    (fragment,) = updated[0].variants[0].fragments
    assert fragment.candidate.available == Frames(7, 10)
    assert fragment.max_frames == 3 and fragment.match == chosen.matches[0]
    assert candidates["z"][0].available == left.available
    result = allocate(updated, FPS, previous=previous)
    assert not result.issues
    clips, _ = assemble_video(
        (first, second), result.placements, candidates, selections, result.issues
    )
    assert tuple(c.source for c in clips) == (
        (Frames(7, 10), right.available) if cut else (Frames(7, 12),)
    )
