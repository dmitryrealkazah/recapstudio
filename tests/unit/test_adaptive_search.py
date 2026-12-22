from fractions import Fraction
from pathlib import Path
from threading import Event
from uuid import UUID

import pytest

from backend.analysis.selections import SelectionResult
from backend.contracts import CheckedRegion, Frames, Selection, Source
from backend.pipeline.adaptive import Script, search
from backend.project import AdmittedVideo, Draft, ProjectFile
from backend.project.video import Film
from tests.fixtures.vertical import FPS, PHRASE_INTERVALS, describe


# @verifies REQ-SEL-009
@pytest.mark.parametrize(
    ("adaptive", "match_at", "radii"),
    [
        (False, None, [2]),
        (True, 15, [15]),
        (True, 30, [15, 30]),
        (True, None, [15, 30, 60, 120]),
    ],
)
def test_search_until_covered(
    tmp_path: Path, adaptive: bool, match_at: int | None, radii: list[int]
) -> None:
    example = describe(tmp_path)
    draft = Draft("Тест", 15 if adaptive else 2, adaptive_search=adaptive)
    opened = ProjectFile(tmp_path / "project.json", draft, (), UUID(int=1), b"")
    source = Source("film", 1, 0, 0, "h264", 320, 180, Fraction(1, 25), 0, 125, FPS)
    film = Film(source, "yuv420p", None, FPS, 125, ())
    video = AdmittedVideo(film, tuple(range(125)), FPS)
    region = CheckedRegion(source, "test", (), Frames(0, 125), (40,))
    script = example.phrases[:1]
    seen: list[float] = []

    def analyze(
        local: ProjectFile, pending: Script, context: Script
    ) -> tuple[SelectionResult, tuple[CheckedRegion, ...]]:
        assert pending == context == script
        seen.append(local.draft.radius_seconds)
        match = example.selections["001"] if seen[-1] == match_at else Selection((), ())
        return SelectionResult(
            {"001": match}, {"001": example.candidates["001"]}, 0, 1, ()
        ), (region,)

    result = search(opened, video, script, PHRASE_INTERVALS[:1], analyze, Event())
    assert seen == radii
    assert result.passes == (tuple((r, 1) for r in radii) if adaptive else ())
    assert bool(result.allocation.placements) == (match_at is not None)
    assert bool(result.allocation.issues) == (match_at is None)
