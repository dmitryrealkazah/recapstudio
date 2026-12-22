from dataclasses import replace

import pytest

from backend.contracts import (
    Candidate,
    Frames,
    Image,
    Match,
    PhraseInterval,
    Selection,
    Sequence,
)
from backend.edit.variants import PhraseVariants, variants_for_intervals
from backend.script import TextPhrase

A = Candidate("a", "shot", Frames(10, 40), (Image("i", 12, ""),))
B = Candidate("b", "shot", Frames(10, 40), (Image("j", 34, ""),))
EARLY = Match("a", Frames(12, 13), "direct", "supported", "Начало")
LATE = Match("b", Frames(34, 35), "direct", "supported", "Конец")


def _row(
    other: Candidate = B,
    matches: tuple[Match, ...] = (EARLY, LATE),
    sequences: tuple[Sequence, ...] = (),
) -> PhraseVariants:
    return variants_for_intervals(
        (TextPhrase("p", 2, "Действие.", 600),),
        (PhraseInterval("p", 0, 25),),
        {"p": (A, other)},
        {"p": Selection(matches, sequences)},
    )[0]


# @verifies REQ-EDIT-002
def test_distinct_cores_are_alternatives() -> None:
    empty, first, last = _row().variants
    assert not empty.fragments
    assert [f.match for f in first.fragments] == [EARLY]
    assert [f.match for f in last.fragments] == [LATE]
    assert first.fragments[0].starts(1) == range(12, 13)
    assert last.fragments[0].starts(1) == range(34, 35)


@pytest.mark.parametrize("match", [EARLY, LATE])
def test_only_matched_alternative_is_available(match: Match) -> None:
    row = _row(matches=(match,))
    empty, selected = row.variants
    assert not empty.fragments
    assert [f.match for f in selected.fragments] == [match]
    assert row.empty_reason is None


def test_all_alternatives_rejected() -> None:
    row = _row(matches=())
    (empty,) = row.variants
    assert not empty.fragments
    assert row.max_coverage == 0
    assert row.empty_reason == "no_match"


def test_repeated_shot_must_have_distinct_cores_and_same_bounds() -> None:
    with pytest.raises(ValueError):
        _row(replace(B, available=Frames(11, 40)))
    with pytest.raises(ValueError):
        _row(replace(B, shot_id="different"))
    with pytest.raises(ValueError):
        _row(replace(B, images=A.images), (EARLY, replace(LATE, core=EARLY.core)))
    with pytest.raises(ValueError):
        _row(sequences=(Sequence(("b", "a"), "Повтор плана"),))


def test_duplicate_csv_id_rejected_before_allocation() -> None:
    line = TextPhrase("p", 2, "Текст.", 0)
    with pytest.raises(ValueError):
        variants_for_intervals(
            (line, replace(line, csv_line=3)),
            (PhraseInterval("p", 0, 25), PhraseInterval("p", 25, 50)),
            {"p": ()},
            {},
        )
