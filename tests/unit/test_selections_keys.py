from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch

from backend.analysis.selections import RequestSpec, _structured, select
from backend.contracts import (
    Frames,
    Image,
    Match,
    PromptLine,
    Runtime,
    Selection,
    Sequence,
    Source,
    Weights,
)
from backend.project import AdmittedVideo, Draft, Film, create_project
from backend.shots import ShotSearch
from tests.fixtures.vertical import FPS, describe


# @verifies REQ-CACHE-004
# @verifies REQ-CACHE-005
def test_skipped_neighbor_affects_key_but_recording_does_not(tmp_path: Path) -> None:
    example = describe(tmp_path)
    p = example.project
    p.film.touch()
    p.csv.touch()
    p.voice_dir.mkdir()
    opened = create_project(
        tmp_path, Draft("Подбор", 2, p.film, p.csv, p.voice_dir, p.analysis)
    )
    source = Source("film", 0, 0, 0, "h264", 320, 180, Fraction(1, 25), 0, 125, FPS)
    film = Film(source, "yuv420p", 8, FPS, 125, ())
    video = AdmittedVideo(film, tuple(range(125)), FPS)
    a, b = example.phrases[:2]
    weights = Weights("a", 1, "a" * 64)
    runtime = Runtime(p.analysis.model, weights, replace(weights, filename="b"), "v1")
    spec = RequestSpec("1", (), "Выбор", "{}")
    evaluate = Mock(return_value=Selection((), ()))
    session = Mock(return_value=nullcontext(evaluate))

    def search(data: bytes) -> ShotSearch:
        image = Image("f60", 60, sha256(data).hexdigest())
        candidate = replace(example.candidates["001"][0], images=(image,))
        return ShotSearch((), {"001": (candidate,), "002": ()}, {"f60": data})

    current = search(b"first")
    with patch("backend.cache.inspect_film", return_value=film):
        select(opened, video, (a, b), current, runtime, spec, session)
        assert evaluate.call_args.args[0].following == PromptLine(b.text, b.anchor_ms)
        changed = replace(a, csv_line=7, recording=tmp_path / "new.wav")
        result = select(opened, video, (changed, b), current, runtime, spec, session)
        assert result.reused == 1 and result.skipped == ("002",)
        session.assert_called_once()
        evaluate.assert_called_once()
        rows = (a, replace(b, text="Новый контекст"))
        assert select(opened, video, rows, current, runtime, spec, session).evaluated
        assert select(
            opened, video, rows, search(b"new"), runtime, spec, session
        ).evaluated
        assert evaluate.call_count == 3


# @verifies REQ-SEL-003
def test_duplicate_reference_in_sequence() -> None:
    match = Match("c0", Frames(0, 1), "direct", "irrelevant", "Фон")
    matches = (match, replace(match, candidate_id="c1", core=Frames(1, 2)))
    assert _structured(Selection(matches, (Sequence(("c1", "c0"), "Порядок"),)))
    assert not _structured(
        Selection(matches, (Sequence(("c0", "c1", "c0"), "Повтор"),))
    )
