from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from backend.contracts import (
    Candidate,
    Frames,
    Image,
    Match,
    Phrase,
    PhraseInterval,
    Selection,
    Sequence,
    VoiceInterval,
    VoiceTrack,
)
from backend.edit.variants import PhraseVariants, phrase_intervals, prepare_variants

FPS = Fraction(24000, 1001)
WAV = Path("voice.wav")


# @verifies REQ-EDIT-001
def test_short_phrases_share_boundaries_without_drift() -> None:
    # При 48 кГц на кадр приходится ровно 2002 отсчёта.
    audio = tuple(VoiceInterval(str(i), i * 1001, (i + 1) * 1001) for i in range(10000))
    tail = VoiceInterval("tail", audio[-1].end_sample, audio[-1].end_sample + 1)
    result = phrase_intervals(VoiceTrack(WAV, 48000, (*audio, tail)), FPS)
    assert result[:-1] == tuple(
        PhraseInterval(str(i), (i + 1) // 2, (i + 2) // 2) for i in range(len(audio))
    )
    assert result[-1] == PhraseInterval("tail", 5000, 5001)


@pytest.mark.parametrize(
    "second",
    [
        VoiceInterval("a", 1, 2),
        VoiceInterval("b", 2, 3),
        VoiceInterval("b", 0, 3),
        VoiceInterval("b", 1, 1),
    ],
)
def test_invalid_audio(second: VoiceInterval) -> None:
    with pytest.raises(ValueError):
        phrase_intervals(
            VoiceTrack(WAV, 48000, (VoiceInterval("a", 0, 1), second)), FPS
        )


def test_source_rate_is_not_timeline_rate() -> None:
    voice = VoiceTrack(WAV, 48000, (VoiceInterval("a", 0, 2002),))
    with pytest.raises(ValueError):
        phrase_intervals(voice, Fraction(2997, 125))


A = Candidate("a", "shot1", Frames(10, 50), (Image("x", 47, ""), Image("y", 49, "")))
B = Candidate("b", "shot2", Frames(50, 60), (Image("z", 51, ""), Image("w", 52, "")))
TURN = Match("a", Frames(47, 50), "direct", "supported", "поворот головы")
LOOK = Match("b", Frames(51, 53), "reaction", "uncertain", "взгляд")
REVERSE = Sequence(("b", "a"), "сначала реакция")
BOTH = Selection((TURN, LOOK), (REVERSE,))


def options(
    duration: int,
    selection: Selection | None = BOTH,
    shots: tuple[Candidate, ...] = (A, B),
) -> PhraseVariants:
    return prepare_variants(
        phrases=(Phrase("p", 2, "текст", 1742, WAV),),
        voice=VoiceTrack(WAV, 48000, (VoiceInterval("p", 0, 2002 * duration),)),
        timeline_fps=FPS,
        candidates={"p": shots},
        selections={} if selection is None else {"p": selection},
    )[0]


# @verifies REQ-EDIT-002
# @verifies REQ-EDIT-003
def test_turn_at_last_frame_survives_every_trim() -> None:
    row = options(6)
    single = row.variants[1]
    (fragment,) = single.fragments
    assert (single.min_frames, single.max_frames) == (3, 6)
    assert fragment.starts(2) == fragment.starts(7) == range(0)
    for length in range(3, 7):
        assert list(fragment.starts(length)) == [50 - length]
    assert row.max_coverage == 6 and row.empty_reason is None


# @verifies REQ-EDIT-008
# @verifies REQ-EDIT-009
def test_keep_single_and_only_authorized_order() -> None:
    row = options(8)
    empty, direct, reaction, reverse = row.variants
    assert empty.fragments == ()
    assert direct.fragments[0].match == TURN and direct.max_frames == 8
    assert reaction.fragments[0].match == LOOK and reaction.max_frames == 8
    assert options(8, Selection(BOTH.matches, ())).variants == (empty, direct, reaction)
    assert (reverse.min_frames, reverse.max_frames) == (5, 8)
    first, second = reverse.fragments
    assert (first.match, second.match) == (LOOK, TURN)
    assert (first.max_frames, second.max_frames) == (5, 6)
    assert first.starts(4) == range(50, 52)
    assert row.anchor_ms == 1742


def test_no_partial_core_or_invented_coverage() -> None:
    assert options(1).empty_reason == "core_too_long"
    assert options(1).max_coverage == 0
    assert len(options(4).variants) == 3
    assert options(100).max_coverage == 50
    assert options(5, None, ()).empty_reason == "no_candidates"
    assert options(5, Selection((), ())).empty_reason == "no_match"


@pytest.mark.parametrize(
    "selection",
    [
        None,
        Selection((TURN, TURN), ()),
        Selection((replace(TURN, candidate_id="other"),), ()),
        Selection((replace(TURN, core=Frames(47, 51)),), ()),
        Selection((replace(TURN, core=Frames(48, 50)),), ()),
        Selection((TURN,), (REVERSE,)),
        Selection(BOTH.matches, (Sequence(("a", "b", "a"), ""),)),
        Selection(BOTH.matches, (Sequence(("a",), ""),)),
    ],
)
def test_invalid_even_if_too_long(selection: Selection | None) -> None:
    with pytest.raises(ValueError):
        options(1, selection)


def test_repeated_or_overlapping_shots() -> None:
    for other in (
        A,
        replace(B, shot_id=A.shot_id),
        replace(B, available=Frames(49, 60)),
    ):
        with pytest.raises(ValueError):
            options(5, BOTH, (A, other))


def test_csv_order_and_zero_frame_phrase() -> None:
    phrases = (Phrase("z", 2, "первая", 900, WAV), Phrase("a", 3, "вторая", 100, WAV))
    voice = VoiceTrack(WAV, 48000, (VoiceInterval("z", 0, 1), VoiceInterval("a", 1, 2)))

    def rows(lines: tuple[Phrase, ...]) -> tuple[PhraseVariants, ...]:
        return prepare_variants(
            phrases=lines,
            voice=voice,
            timeline_fps=FPS,
            candidates={"a": (), "z": (A, B)},
            selections={"z": BOTH},
        )

    first, second = rows(phrases)
    assert first.interval == PhraseInterval("z", 0, 0) and first.max_coverage == 0
    assert second.interval == PhraseInterval("a", 0, 1)
    with pytest.raises(ValueError):
        rows(phrases[::-1])
    with pytest.raises(ValueError):
        rows((replace(phrases[0], csv_line=4), phrases[1]))
