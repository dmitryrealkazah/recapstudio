from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from backend.contracts import (
    Candidate,
    Frames,
    Image,
    Issue,
    Match,
    Selection,
    Sequence,
    Source,
)
from backend.edit.subtitles import assemble_subtitles
from backend.project.video import AdmittedVideo, Film
from backend.script import TextPhrase, load_subtitle_script


def _video(fps: Fraction = Fraction(25)) -> AdmittedVideo:
    source = Source("film.mkv", 1, 0, 0, "h264", 1280, 720, 1 / fps, 0, 500, fps)
    film = Film(source, "yuv420p", 8, fps, 500, ())
    return AdmittedVideo(film, tuple(range(500)), film.timeline_fps)


def _candidate(cid: str, start: int, end: int) -> Candidate:
    return Candidate(cid, cid, Frames(start, end), (Image(cid, start, ""),))


def _match(c: Candidate) -> Match:
    start = c.images[0].frame
    return Match(
        c.candidate_id, Frames(start, start + 1), "direct", "supported", "Виден"
    )


# @verifies REQ-SUB-002
# @verifies REQ-SUB-008
def test_from_csv_to_compacted_timeline(tmp_path: Path) -> None:
    path = tmp_path / "script.csv"
    path.write_text(
        "id;time;text\n"
        "1;00:00:04.000; Привет!  \t Пока. \n"
        "2;00:00:04.040;1234567. 123456.\n"
        "3;00:00:05.120;1234567890123456\n"
        "4;00:00:01.000;1234567890123456\n",
        encoding="utf8",
    )
    video = _video()
    phrases = load_subtitle_script(path, video.duration_seconds)
    a = _candidate("a", 100, 101)
    b = replace(_candidate("b", 101, 128), shot_id=a.shot_id)
    left = _candidate("left", 10, 15)
    right = _candidate("right", 40, 50)
    uncertain = replace(_match(b), identity="uncertain", evidence="Лицо в тени")
    result = assemble_subtitles(
        phrases=phrases,
        video=video,
        reading_speed=15,
        line_limit=5,
        candidates={"1": (a,), "2": (b,), "3": (), "4": (left, right)},
        selections={
            "1": Selection((_match(a),), ()),
            "2": Selection((uncertain,), ()),
            "4": Selection(
                (_match(left), _match(right)),
                (Sequence(("right", "left"), "Сначала действие, затем реакция"),),
            ),
        },
    )

    # @verifies REQ-OUT-010
    # @verifies REQ-SUB-001
    first, second, gap, last = result.phrases
    assert [p.target_frames for p in result.phrases] == [25, 27, 26, 27]
    assert [p.end_frame for p in result.phrases] == [1, 28, 54, 69]
    assert first.shortened and first.actual_seconds == Fraction(1, 25)
    assert last.shortened and last.target_seconds == Fraction(16, 15)
    assert last.actual_seconds == Fraction(15, 25)
    assert not gap.shortened and not second.shortened

    # @verifies REQ-SUB-009
    # @verifies REQ-OUT-013
    (cue,) = first.cues
    assert (cue.start_frame, cue.end_frame) == (0, 1)
    assert cue.text == "Привет!\nПока."
    assert len(cue.warnings) == 3

    # @verifies REQ-SUB-005
    # @verifies REQ-OUT-007
    merged, action, reaction = result.clips
    assert [(p.phrase_id, p.timeline) for p in merged.placements] == [
        ("1", Frames(0, 1)),
        ("2", Frames(1, 28)),
    ]
    assert [(c.start_frame, c.end_frame) for c in second.cues] == [(1, 15), (15, 28)]

    # @verifies REQ-EDIT-010
    # @verifies REQ-EDIT-009
    assert (merged.source, merged.timeline) == (Frames(100, 128), Frames(0, 28))
    assert (action.source, action.timeline) == (Frames(40, 50), Frames(54, 64))
    assert (reaction.source, reaction.timeline) == (Frames(10, 15), Frames(64, 69))

    # @verifies REQ-SUB-003
    # @verifies REQ-OUT-004
    assert (gap.cues[0].start_frame, gap.cues[-1].end_frame) == (28, 54)
    identity, missing = result.issues
    assert missing == Issue("gap", "3", Frames(28, 54), "В окне нет доступного видео")
    # @verifies REQ-OUT-006
    assert identity == Issue("identity", "2", Frames(1, 28), "Лицо в тени")


# @verifies REQ-EDIT-007
# @verifies REQ-EDIT-004
def test_alternative_core_frees_only_possible_frame_for_neighbor() -> None:
    shared = _candidate("early", 0, 50)
    other = replace(shared, candidate_id="late", images=(Image("late", 49, ""),))
    result = assemble_subtitles(
        phrases=(TextPhrase("a", 2, "Да.", 0), TextPhrase("b", 3, "Нет.", 0)),
        video=_video(),
        reading_speed=15,
        line_limit=42,
        candidates={"a": (shared, other), "b": (shared,)},
        selections={
            "a": Selection((_match(shared), _match(other)), ()),
            "b": Selection((_match(shared),), ()),
        },
    )
    assert not result.issues
    assert [clip.source for clip in result.clips] == [Frames(25, 50), Frames(0, 25)]
    assert [clip.timeline for clip in result.clips] == [Frames(0, 25), Frames(25, 50)]
    assert result.clips[0].placements[0].candidate_id == "late"


# @verifies REQ-EDIT-006
def test_prefer_coverage_before_shortening() -> None:
    short = _candidate("direct", 10, 20)
    long = _candidate("reaction", 40, 60)
    result = assemble_subtitles(
        phrases=(TextPhrase("p", 2, "Да.", 500),),
        video=_video(Fraction(2997, 125)),
        reading_speed=15,
        line_limit=42,
        candidates={"p": (short, long)},
        selections={
            "p": Selection((_match(short), replace(_match(long), role="reaction")), ())
        },
    )
    (clip,) = result.clips
    assert clip.source == long.available
    assert result.phrases[0].target_frames == 24
    assert result.phrases[0].actual_seconds == Fraction(20 * 1001, 24000)
    assert not result.issues
