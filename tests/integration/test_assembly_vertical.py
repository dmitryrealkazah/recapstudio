from dataclasses import replace
from pathlib import Path

from backend.contracts import Frames, Issue, VoiceTrack
from backend.edit.assembly import assemble
from tests.fixtures.vertical import (
    FPS,
    GAP,
    PHRASE_INTERVALS,
    PLACEMENTS,
    RATE,
    VOICE,
    describe,
)


# @verifies REQ-EDIT-010
# @verifies REQ-OUT-007
def test_vertical_plan_and_full_report_intervals(tmp_path: Path) -> None:
    example = describe(tmp_path)
    voice = VoiceTrack(tmp_path / "reference.wav", RATE, VOICE)
    result = assemble(
        video=example.project.film,
        fps=FPS,
        voice=voice,
        phrases=PHRASE_INTERVALS,
        placements=PLACEMENTS,
        issues=(GAP,),
        candidates=example.candidates,
        selections=example.selections,
    )
    assert result.plan == example.expected
    assert result.plan.voice is voice
    assert result.phrases == PHRASE_INTERVALS
    assert result.plan.clips[1].timeline.end == 66
    assert result.phrases[2].end_frame == 76


# @verifies REQ-EDIT-010
def test_chain_of_three_phrases(tmp_path: Path) -> None:
    example = describe(tmp_path)
    third = replace(PLACEMENTS[2], shot_id="blue", source=Frames(101, 116))
    candidate = replace(example.candidates["002"][0], candidate_id="R1")
    selection = example.selections["003"]
    match = replace(selection.matches[0], core=Frames(105, 107))
    parts = (*PLACEMENTS[:2], third)
    result = assemble(
        video=example.project.film,
        fps=FPS,
        voice=example.expected.voice,
        phrases=PHRASE_INTERVALS,
        placements=(*parts, PLACEMENTS[3]),
        issues=(GAP,),
        candidates={**example.candidates, "003": (candidate,)},
        selections={**example.selections, "003": replace(selection, matches=(match,))},
    )
    clip = result.plan.clips[0]
    assert clip.placements == parts
    assert clip.source == Frames(50, 116)
    assert clip.timeline == Frames(0, 66)


# @verifies REQ-EDIT-002
# @verifies REQ-OUT-006
def test_one_phrase_two_shots_and_local_identity(tmp_path: Path) -> None:
    example = describe(tmp_path)
    # Разделить первую реплику между красным и синим планами.
    red = replace(PLACEMENTS[2], phrase_id="001", timeline=Frames(0, 15))
    blue = replace(PLACEMENTS[0], source=Frames(57, 67), timeline=Frames(15, 25))
    selection = example.selections["001"]
    uncertain = replace(
        selection.matches[0], identity="uncertain", evidence="Лицо в тени"
    )
    result = assemble(
        video=example.project.film,
        fps=FPS,
        voice=example.expected.voice,
        phrases=PHRASE_INTERVALS,
        placements=(red, blue, PLACEMENTS[1], PLACEMENTS[3]),
        issues=(Issue("gap", "003", Frames(51, 76), "Конфликт"),),
        candidates={
            **example.candidates,
            "001": example.candidates["003"] + example.candidates["001"],
        },
        selections={
            **example.selections,
            "001": replace(
                selection, matches=(*example.selections["003"].matches, uncertain)
            ),
        },
    )
    assert [c.placements for c in result.plan.clips[:2]] == [(red,), (blue,)]
    assert result.plan.issues[1:] == (
        Issue("identity", "001", Frames(15, 25), "Лицо в тени"),
    )
