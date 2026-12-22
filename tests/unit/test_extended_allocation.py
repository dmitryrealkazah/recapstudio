from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from backend.contracts import (
    Candidate,
    CheckedRegion,
    Frames,
    Image,
    Issue,
    Match,
    Phrase,
    PhraseInterval,
    Selection,
    Sequence,
    Source,
)
from backend.edit.adaptive import extend
from backend.edit.allocation import allocate
from backend.edit.variants import PhraseVariants, variants_for_intervals
from backend.script import TextPhrase

FPS = Fraction(25)


def shot(cid: str, start: int, end: int, padding: int = 0) -> Candidate:
    return Candidate(
        cid,
        f"s{start}",
        Frames(start - padding, end + padding),
        (Image("first", start, ""), Image("last", end - 1, "")),
    )


def select(
    *shots: Candidate, order: tuple[str, ...] = (), uncertain: str = ""
) -> Selection:
    return Selection(
        tuple(
            Match(
                c.candidate_id,
                Frames(c.images[0].frame, c.images[-1].frame + 1),
                "direct",
                "uncertain" if c.candidate_id == uncertain else "supported",
                "герой",
            )
            for c in shots
        ),
        (Sequence(order, "событие"),) if order else (),
    )


def subtitles(
    shots: Mapping[str, tuple[Candidate, ...]], selections: dict[str, Selection]
) -> tuple[PhraseVariants, ...]:
    return variants_for_intervals(
        tuple(TextPhrase(pid, i + 2, "текст", 0) for i, pid in enumerate(shots)),
        tuple(PhraseInterval(pid, 4 * i, 4 * i + 4) for i, pid in enumerate(shots)),
        shots,
        selections,
    )


# @verifies REQ-SUB-010
def test_core_only_for_subtitles_and_no_shift_for_voice() -> None:
    a = shot("a", 10, 15, padding=4)
    shots, selections = {"1": (a,)}, {"1": select(a)}
    rows = subtitles(shots, selections)
    result = allocate(rows, FPS)
    assert not result.issues
    (p,) = result.placements
    assert (p.source, p.timeline) == (Frames(10, 15), Frames(0, 5))
    voice = variants_for_intervals(
        (Phrase("1", 2, "текст", 0, Path("voice.wav")),),
        (rows[0].interval,),
        shots,
        selections,
    )
    assert voice[0].empty_reason == "core_too_long"
    assert not allocate(voice, FPS).placements


# @verifies REQ-SUB-010
# @verifies REQ-EDIT-009
def test_only_approved_sequence_and_cumulative_shift_including_issues() -> None:
    a, b = shot("a", 10, 13), shot("b", 20, 22)
    c, d = shot("c", 30, 36), shot("d", 40, 42)
    shots = {"1": (a, b), "2": (c,), "3": (d,), "4": ()}
    selections = {"1": select(a, b), "2": select(c), "3": select(d, uncertain="d")}
    assert allocate(subtitles(shots, selections), FPS).issues[0].timeline == Frames(
        3, 4
    )
    selections["1"] = select(a, b, order=("b", "a"))
    result = allocate(subtitles(shots, selections), FPS)
    assert [(p.candidate_id, p.timeline) for p in result.placements] == [
        ("b", Frames(0, 2)),
        ("a", Frames(2, 5)),
        ("c", Frames(5, 11)),
        ("d", Frames(11, 13)),
    ]
    assert result.issues == (
        Issue("identity", "3", Frames(11, 13), "герой"),
        Issue("gap", "3", Frames(13, 15), "Не хватает длины подходящих фрагментов"),
        Issue("gap", "4", Frames(15, 19), "В окне нет доступного видео"),
    )


# @verifies REQ-EDIT-008
def test_extended_tail_joins_next_shot_before_distance() -> None:
    a, b = shot("a", 20, 25), shot("b", 0, 4)
    c = replace(shot("c", 25, 29), shot_id=a.shot_id)
    rows = subtitles({"1": (a,), "2": (b, c)}, {"1": select(a), "2": select(b, c)})
    assert [p.candidate_id for p in allocate(rows, FPS).placements] == ["a", "c"]


# @verifies REQ-EDIT-006
# @verifies REQ-EDIT-004
def test_long_event_cannot_buy_coverage_at_another_rows_expense() -> None:
    a, b, c = shot("a", 0, 20), shot("b", 30, 33), shot("c", 10, 14)
    rows = subtitles({"1": (a, b), "2": (c,)}, {"1": select(a, b), "2": select(c)})
    result = allocate(rows, FPS)
    assert [p.candidate_id for p in result.placements] == ["b", "c"]
    assert result.issues[0].timeline == Frames(3, 4)


# @verifies REQ-EDIT-006
def test_joint_minimum_extension_not_first_rows_minimum() -> None:
    shared = shot("a", 0, 5)
    b, c = shot("b", 10, 16), shot("c", 20, 32)
    rows = subtitles(
        {"1": (shared, b), "2": (shared, c)},
        {"1": select(shared, b), "2": select(shared, c)},
    )
    assert [p.candidate_id for p in allocate(rows, FPS).placements] == ["b", "a"]


# @verifies REQ-EDIT-006
def test_minimum_extension_before_identity_and_normal_sequence_stays_capped() -> None:
    a, b = shot("a", 0, 10), shot("b", 20, 25)
    rows = subtitles({"1": (a, b)}, {"1": select(a, b, uncertain="b")})
    assert allocate(rows, FPS).placements[0].candidate_id == "b"
    c, d = shot("c", 31, 32, 1), shot("d", 41, 42, 1)
    rows = subtitles({"1": (a, c, d)}, {"1": select(a, c, d, order=("c", "d"))})
    result = allocate(rows, FPS)
    assert [p.candidate_id for p in result.placements] == ["c", "d"]
    assert result.placements[-1].timeline.end == 4


# @verifies REQ-SEL-009
# @verifies REQ-EDIT-007
def test_extend_empty_and_partial_rows_keeping_full_and_extended_sources() -> None:
    a, b, c = shot("a", 0, 5), shot("b", 10, 12), shot("c", 20, 24)
    shots = {"1": (a,), "2": (b,), "3": (), "4": (c,)}
    selections = {"1": select(a), "2": select(b), "4": select(c)}
    rows = subtitles(shots, selections)
    previous = allocate(rows, FPS)
    assert [i.phrase_id for i in previous.issues] == ["2", "3"]
    film = Source("film", 1, 0, 0, "h264", 16, 16, 1 / FPS, 0, 100, FPS)
    region = CheckedRegion(film, "v1", (), Frames(0, 100), (10, 20, 30, 40))
    fresh, new = shot("b", 30, 36), shot("d", 40, 45)
    updated, _, _ = extend(
        rows,
        previous,
        shots,
        selections,
        {"2": (a, fresh), "3": (new,)},
        {"2": select(a, fresh), "3": select(new)},
        (region,),
    )
    result = allocate(updated, FPS, previous=previous)
    assert not result.issues
    assert [p.source for p in result.placements] == [
        a.available,
        fresh.available,
        new.available,
        c.available,
    ]
    assert result.placements[-1].timeline == Frames(16, 20)
