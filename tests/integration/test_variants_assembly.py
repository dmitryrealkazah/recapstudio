from pathlib import Path

from backend.audio import prepare_voice
from backend.contracts import Frames, Placement, Selection, Sequence
from backend.edit.assembly import assemble
from backend.edit.variants import prepare_variants
from tests.fixtures.vertical import FPS, GAP, PHRASE_INTERVALS, PLACEMENTS, generate


# @verifies REQ-EDIT-001
# @verifies REQ-EDIT-003
def test_voice_to_variants_to_assembly(tmp_path: Path) -> None:
    example = generate(tmp_path)
    voice = prepare_voice(example.phrases, tmp_path / "voice.wav")
    rows = prepare_variants(
        phrases=example.phrases,
        voice=voice,
        timeline_fps=FPS,
        candidates=example.candidates,
        selections=example.selections,
    )
    intervals = tuple(row.interval for row in rows)
    assert intervals == PHRASE_INTERVALS
    assert [row.max_coverage for row in rows] == [25, 26, 25, 25]
    placements = []
    for row, fixed in zip(rows, PLACEMENTS, strict=True):
        (fragment,) = row.variants[1].fragments
        length = fixed.timeline.end - fixed.timeline.start
        start = fixed.source.start
        assert start in fragment.starts(length)
        placements.append(
            Placement(
                row.interval.phrase_id,
                fragment.candidate.candidate_id,
                fragment.candidate.shot_id,
                Frames(start, start + length),
                fixed.timeline,
            )
        )
    result = assemble(
        video=example.project.film,
        fps=FPS,
        voice=voice,
        phrases=intervals,
        placements=tuple(placements),
        candidates=example.candidates,
        selections=example.selections,
        issues=(GAP,),
    )
    assert result.plan.clips == example.expected.clips
    assert result.plan.voice is voice


# @verifies REQ-EDIT-008
# @verifies REQ-EDIT-009
def test_single_and_reverse_both_fit_same_voice(tmp_path: Path) -> None:
    example = generate(tmp_path)
    phrases = example.phrases[:1]
    voice = prepare_voice(phrases, tmp_path / "one.wav")
    red, blue = (example.candidates[pid][0] for pid in ("003", "001"))
    candidates = {"001": (red, blue)}
    selections = {
        "001": Selection(
            tuple(example.selections[pid].matches[0] for pid in ("003", "001")),
            (Sequence(("B1", "R1"), "синий до красного"),),
        )
    }
    (row,) = prepare_variants(
        phrases=phrases,
        voice=voice,
        timeline_fps=FPS,
        candidates=candidates,
        selections=selections,
    )
    empty, _, single, reverse = row.variants
    assert not empty.fragments
    for variant, lengths, expected in (
        (single, (26,), ["blue"]),
        (reverse, (16, 10), ["blue", "red"]),
    ):
        placements = []
        cursor = 0
        for part, length in zip(variant.fragments, lengths, strict=True):
            start = part.starts(length)[0]
            placements.append(
                Placement(
                    "001",
                    part.candidate.candidate_id,
                    part.candidate.shot_id,
                    Frames(start, start + length),
                    Frames(cursor, cursor + length),
                )
            )
            cursor += length
        result = assemble(
            video=example.project.film,
            fps=FPS,
            voice=voice,
            phrases=(row.interval,),
            placements=tuple(placements),
            candidates=candidates,
            selections=selections,
        )
        assert [c.placements[0].shot_id for c in result.plan.clips] == expected
        assert cursor == variant.max_frames == row.interval.end_frame
