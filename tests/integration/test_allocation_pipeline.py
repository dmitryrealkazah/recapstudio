from fractions import Fraction
from pathlib import Path

import pytest

from backend.contracts import (
    Candidate,
    Frames,
    Image,
    Issue,
    Match,
    Phrase,
    Selection,
    VoiceInterval,
    VoiceTrack,
)
from backend.edit.allocation import allocate
from backend.edit.assembly import assemble
from backend.edit.variants import prepare_variants
from experiments.allocation import Plan, Rows, cases, chain


def _check(rows: Rows, expected: Plan) -> None:
    result = allocate(rows, Fraction(25))
    actual = []
    for row in rows:
        cursor = row.interval.start_frame
        cuts = []
        for p in result.placements:
            if p.phrase_id == row.interval.phrase_id:
                cursor_end = cursor + p.source.end - p.source.start
                assert p.timeline == Frames(cursor, cursor_end)
                cursor = cursor_end
                cuts.append((p.candidate_id, p.source.start, p.source.end))
        actual.append(tuple(cuts))
    assert tuple(actual) == expected


# @verifies REQ-EDIT-006
# @verifies REQ-SEL-007
@pytest.mark.parametrize(("name", "rows", "expected"), list(cases()))
def test_s04(name: str, rows: Rows, expected: Plan) -> None:
    _check(rows, expected)
    if name == "coverage":
        assert allocate(rows, Fraction(25)).issues == (
            Issue("identity", "1", Frames(0, 150), "контроль"),
        )
    if name == "identity":
        assert not allocate(rows, Fraction(25)).issues


# @verifies REQ-EDIT-004
# @verifies REQ-EDIT-007
def test_transitive_competition() -> None:
    _check(*chain(128))


# @verifies REQ-EDIT-003
# @verifies REQ-EDIT-005
@pytest.mark.parametrize("middle", [1, 1920])
def test_assembly_across_rounded_row(middle: int) -> None:
    wav = Path("voice.wav")
    phrases = tuple(
        Phrase(str(i), i, "текст", anchor, wav)
        for i, anchor in enumerate((40, 100, 160), 1)
    )
    boundary = 3840 + middle
    voice = VoiceTrack(
        wav,
        48000,
        (
            VoiceInterval("1", 0, 3840),
            VoiceInterval("2", 3840, boundary),
            VoiceInterval("3", boundary, 7680 if middle == 1 else 9600),
        ),
    )
    candidates = {
        "1": (
            Candidate("L", "S", Frames(0, 2), (Image("a", 0, ""), Image("b", 1, ""))),
        ),
        "2": (),
        "3": (Candidate("R", "S", Frames(2, 5), (Image("c", 3, ""),)),),
    }
    selections = {
        "1": Selection((Match("L", Frames(0, 2), "direct", "supported", "видно"),), ()),
        "3": Selection(
            (Match("R", Frames(3, 4), "direct", "uncertain", "профиль"),), ()
        ),
    }
    fps = Fraction(25)
    rows = prepare_variants(
        phrases=phrases,
        voice=voice,
        timeline_fps=fps,
        candidates=candidates,
        selections=selections,
    )
    result = allocate(rows, fps)
    plan = assemble(
        video=Path("film.mkv"),
        fps=fps,
        voice=voice,
        phrases=tuple(row.interval for row in rows),
        candidates=candidates,
        selections=selections,
        placements=result.placements,
        issues=result.issues,
    ).plan
    assert plan.voice == voice
    assert plan.issues == result.issues
    if middle == 1:
        assert len(plan.clips) == 1
        clip = plan.clips[0]
        assert clip.source == clip.timeline == Frames(0, 4)
        assert clip.placements == result.placements
        assert plan.issues == (Issue("identity", "3", Frames(2, 4), "профиль"),)
    else:
        assert len(plan.clips) == 2
        assert plan.clips[1].source == plan.clips[1].timeline == Frames(3, 5)
        assert plan.issues == (
            Issue("gap", "2", Frames(2, 3), "В окне нет доступного видео"),
            Issue("identity", "3", Frames(3, 5), "профиль"),
        )
