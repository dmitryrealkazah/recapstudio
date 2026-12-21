from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from backend.contracts import (
    Candidate,
    Clip,
    Frames,
    Issue,
    Match,
    PhraseInterval,
    Placement,
    Selection,
    VoiceInterval,
    VoiceTrack,
)
from backend.edit.assembly import Assembly, assemble

VOICE = VoiceTrack(
    Path("voice.wav"), 100, (VoiceInterval("a", 0, 300), VoiceInterval("b", 300, 500))
)
PHRASES = (PhraseInterval("a", 0, 75), PhraseInterval("b", 75, 125))
A = Placement("a", "1", "shot", Frames(100, 175), Frames(0, 75))
B = Placement("b", "1", "shot", Frames(175, 225), Frames(75, 125))
MARK = Issue("identity", "b", B.timeline, "Лицо в тени")
WINDOW = Frames(170, 230)
CORE = Frames(190, 200)


def build(
    placements: tuple[Placement, ...] = (A, B),
    issues: tuple[Issue, ...] = (),
    *,
    second_shot: str = "shot",
    second_window: Frames = WINDOW,
    second_core: Frames = CORE,
    voice: VoiceTrack = VOICE,
    phrases: tuple[PhraseInterval, ...] = PHRASES,
) -> Assembly:
    return assemble(
        video=Path("film.mkv"),
        fps=Fraction(25),
        voice=voice,
        phrases=phrases,
        placements=placements,
        issues=issues,
        candidates={
            "a": (Candidate("1", "shot", A.source, ()),),
            "b": (Candidate("1", second_shot, second_window, ()),),
        },
        selections={
            "a": Selection(
                (Match("1", Frames(110, 115), "direct", "supported", "Виден герой"),),
                (),
            ),
            "b": Selection(
                (Match("1", second_core, "direct", "uncertain", MARK.reason),), ()
            ),
        },
    )


# @verifies REQ-EDIT-010
# @verifies REQ-OUT-007
def test_adjacent_frames_keep_both_phrases() -> None:
    result = build((B, A))
    assert result.plan.clips == (Clip("c1", Frames(100, 225), Frames(0, 125), (A, B)),)
    assert result.phrases == PHRASES
    assert result.plan.issues == (MARK,)


# @verifies REQ-OUT-006
def test_keep_narrow_note_and_ignore_unused_match() -> None:
    narrow = replace(MARK, timeline=Frames(80, 90), reason="Виден только профиль")
    assert build(issues=(narrow,)).plan.issues == (narrow,)
    gap = Issue("gap", "b", B.timeline, "Конфликт")
    assert build((A,), (gap,)).plan.issues == (gap,)


# @verifies REQ-EDIT-002
# @verifies REQ-EDIT-010
@pytest.mark.parametrize(
    ("second", "issues"),
    [
        (replace(B, source=Frames(176, 226)), ()),
        (
            replace(B, source=Frames(175, 224), timeline=Frames(76, 125)),
            (Issue("gap", "b", Frames(75, 76), "Нет кадров"),),
        ),
        (replace(B, shot_id="next"), ()),
    ],
)
def test_cut(second: Placement, issues: tuple[Issue, ...]) -> None:
    clips = build((A, second), issues, second_shot=second.shot_id).plan.clips
    assert [c.placements for c in clips] == [(A,), (second,)]


@pytest.mark.parametrize(
    ("second", "issues", "message"),
    [
        (replace(B, shot_id="other"), (), "границы"),
        (replace(B, source=Frames(174, 224)), (), "Повтор"),
        (replace(B, source=Frames(175, 224)), (), "темп"),
        (replace(B, candidate_id="unknown"), (), "кандидат"),
        (replace(B, timeline=Frames(76, 125)), (), "покрытие"),
        (replace(B, timeline=Frames(74, 125)), (), "покрытие"),
        (B, (Issue("gap", "b", B.timeline, "Конфликт"),), "покрытие"),
        (B, (replace(MARK, timeline=Frames(74, 90)),), "Пометка"),
        (B, (replace(MARK, reason=" "),), "причина"),
    ],
)
def test_invalid_placement_or_issue(
    second: Placement, issues: tuple[Issue, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build((A, second), issues)


# @verifies REQ-EDIT-010
def test_own_window_and_core_required() -> None:
    with pytest.raises(ValueError, match="окна"):
        build(second_window=Frames(176, 230))
    with pytest.raises(ValueError, match="ядра"):
        build(second_core=Frames(190, 226))


def test_empty_video_and_subframe_phrase() -> None:
    voice = replace(
        VOICE, intervals=(VoiceInterval("a", 0, 1), VoiceInterval("b", 1, 499))
    )
    phrases = (PhraseInterval("a", 0, 0), PhraseInterval("b", 0, 125))
    gap = Issue("gap", "b", Frames(0, 125), "Нет видео")
    result = build((), (gap,), voice=voice, phrases=phrases)
    assert result.phrases == phrases
    assert result.plan.clips == ()
    assert result.plan.issues == (gap,)
    with pytest.raises(ValueError, match="Граница"):
        build(voice=voice)
    with pytest.raises(ValueError, match="Граница"):
        build((), voice=voice, phrases=(phrases[0], PhraseInterval("b", 0, 124)))
