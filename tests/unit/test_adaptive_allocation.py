from dataclasses import replace
from fractions import Fraction

import pytest

from backend.contracts import Frames
from backend.edit.allocation import allocate
from experiments.allocation import Part, Row, prepare

FPS = Fraction(25)


# @verifies REQ-EDIT-007
@pytest.mark.parametrize("duration", [4, 6])
def test_keep_sequence_and_update_shot_id(duration: int) -> None:
    parts = (
        Part("A", 0, 2, (0, 1), uncertain=True),
        Part("B", 8, 10, (9, 10)),
    )
    initial = Row(duration, 5, parts, ("B", "A"))
    previous = allocate(prepare(initial), FPS)
    (row,) = prepare(
        replace(initial, parts=(replace(parts[0], shot="merged"), parts[1]))
    )
    (other,) = prepare(Row(duration, 5, (Part("C", 20, 24),)))
    row = replace(row, variants=(row.variants[-1], *other.variants))
    assert allocate((row,), FPS).placements[0].candidate_id == "C"
    result = allocate((row,), FPS, previous=previous)
    b, a = previous.placements
    assert result.placements == (b, replace(a, shot_id="merged"))
    assert result.issues == previous.issues


# @verifies REQ-EDIT-007
# @verifies REQ-EDIT-004
def test_larger_window_but_only_equal_coverage_after_conflict() -> None:
    old = Part("A", 0, 2, (0, 1), uncertain=True)
    fixed = Row(2, 13, (Part("B", 12, 14),))
    previous = allocate(prepare(Row(4, 0, (old,)), fixed), FPS)
    row, full = prepare(Row(4, 11, (old, Part("C", 10, 14, (10, 11), shot="B"))), fixed)
    full = replace(full, variants=full.variants[1:])
    assert allocate((row, full), FPS).placements[0].candidate_id == "C"
    result = allocate((row, full), FPS, previous=previous)
    assert result.placements == previous.placements


# @verifies REQ-EDIT-007
def test_joint_improvement_releases_old_frames_for_empty_row() -> None:
    old = Part("A", 0, 2)
    unmatched = Row(2, 0, (Part("X", 0, 2, background=True),))
    previous = allocate(prepare(Row(4, 0, (old,)), unmatched), FPS)
    rows = prepare(
        Row(4, 0, (old, Part("B", 8, 11))),
        Row(2, 0, (Part("C", 0, 2, shot="A"),)),
    )
    result = allocate(rows, FPS, previous=previous)
    assert [(p.phrase_id, p.source) for p in result.placements] == [
        ("1", Frames(8, 11)),
        ("2", Frames(0, 2)),
    ]


# @verifies REQ-EDIT-007
def test_cannot_shorten_old_choice_for_greater_total_coverage() -> None:
    first = Row(4, 0, (Part("A", 0, 2, (0, 1)),))
    second = Row(5, 3, (Part("B", 1, 6, shot="A"),))
    unmatched = replace(second, parts=(replace(second.parts[0], background=True),))
    previous = allocate(prepare(first, unmatched), FPS)
    rows = prepare(first, second)
    assert allocate(rows, FPS).placements[-1].candidate_id == "B"
    assert allocate(rows, FPS, previous=previous).placements == previous.placements


# @verifies REQ-EDIT-007
def test_reject_missing_duplicate_or_changed_previous_choice() -> None:
    (row,) = prepare(Row(4, 0, (Part("A", 0, 2),)))
    previous = allocate((row,), FPS)
    empty, old = row.variants
    (fragment,) = old.fragments
    shifted = replace(fragment.candidate, available=Frames(1, 3))
    for variants in (
        (empty,),
        (old, old),
        (replace(old, fragments=(replace(fragment, candidate=shifted),)),),
        (replace(old, fragments=(replace(fragment, max_frames=1),)),),
    ):
        with pytest.raises(ValueError, match="прежн"):
            allocate((replace(row, variants=variants),), FPS, previous=previous)
    with pytest.raises(ValueError, match="прежн"):
        allocate((), FPS, previous=previous)
