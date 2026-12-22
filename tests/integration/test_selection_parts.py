from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from backend.analysis.selections import select
from backend.contracts import (
    Candidate,
    Frames,
    Image,
    PhraseInterval,
    QwenInput,
    Selection,
)
from backend.edit.variants import variants_for_intervals
from backend.project import (
    AdmittedVideo,
    Draft,
    ProjectFile,
    admit_video,
    create_project,
)
from backend.script import TextPhrase, load_subtitle_script
from backend.shots import ShotSearch
from tests.fixtures.vertical import generate
from tests.integration.test_selections import RUNTIME, SPEC, Adapter

type Inputs = tuple[ProjectFile, AdmittedVideo, tuple[TextPhrase, ...], ShotSearch]


@pytest.fixture
def scene(tmp_path: Path) -> Inputs:
    p = generate(tmp_path).project
    opened = create_project(
        p.film.parent,
        Draft("Титры", 0.8, p.film, p.csv, analysis=p.analysis, mode="subtitles"),
    )
    video = admit_video(p.film)
    rows = load_subtitle_script(p.csv, video.duration_seconds)[:3]
    png = {str(i): bytes([i]) for i in range(4)}
    images = tuple(Image(k, int(k), sha256(v).hexdigest()) for k, v in png.items())
    candidates: dict[str, tuple[Candidate, ...]] = {
        row.phrase_id: (
            Candidate(f"{row.phrase_id}:A", "A", Frames(0, 3), images[:3]),
            Candidate(f"{row.phrase_id}:B", "B", Frames(3, 4), images[3:]),
        )
        for row in rows
    }
    candidates[rows[-1].phrase_id] = ()
    return opened, video, rows, ShotSearch((), candidates, png)


def split(query: QwenInput, png: Mapping[str, bytes]) -> tuple[Candidate, ...]:
    a, b = query.candidates
    assert (a.candidate_id, b.candidate_id) == ("c0", "c1")
    assert set(png) == {"0", "1", "2", "3"}
    return (
        replace(a, candidate_id="c0_p0", images=a.images[:2]),
        replace(a, candidate_id="c0_p1", images=a.images[1:]),
        b,
    )


class PartsAdapter(Adapter):
    def evaluate(self, query: QwenInput, png: Mapping[str, bytes]) -> Selection:
        parts = split(query, png)
        # Обычный адаптер ожидает уникальные изображения в каждом запросе.
        result = super().evaluate(query, png)
        a, b = result.matches
        left = replace(a, candidate_id=parts[0].candidate_id, core=Frames(0, 2))
        right = replace(a, candidate_id=parts[1].candidate_id, core=Frames(1, 3))
        sequence = replace(result.sequences[0], candidate_ids=("c1", "c0_p1"))
        return Selection((left, right, b), (sequence,))


# @verifies REQ-PRJ-006
# @verifies REQ-CACHE-005
def test_parts_and_cache(scene: Inputs) -> None:
    opened, video, rows, search = scene
    pid = rows[0].phrase_id
    plain = select(*scene, RUNTIME, SPEC, Adapter().open)
    assert plain.candidates == search.candidates
    first = select(*scene, RUNTIME, SPEC, PartsAdapter().open, expand=split)
    assert (first.evaluated, first.reused) == (2, 0)
    assert select(*scene, RUNTIME, SPEC, Adapter().open).reused == 2
    a, b = search.candidates[pid]
    search.candidates[pid] = (replace(a, candidate_id="new", shot_id="X"), b)
    adapter = PartsAdapter()
    events: list[tuple[int, int, str]] = []
    # @verifies REQ-RUN-002
    again = select(
        opened,
        video,
        rows,
        search,
        RUNTIME,
        SPEC,
        adapter.open,
        expand=split,
        progress=lambda i, n, k: events.append((i, n, k)),
    )
    assert events == [(i, 3, row.phrase_id) for i, row in enumerate(rows, 1)]
    assert again.reused == 2 and adapter.loads == 0
    assert again.candidates[rows[-1].phrase_id] == ()
    left, right, other = again.candidates[pid]
    assert left.shot_id == right.shot_id == "X"
    assert left.available == right.available == a.available
    assert left.images == a.images[:2] and right.images == a.images[1:]
    assert other == b and left.candidate_id != first.candidates[pid][0].candidate_id
    ids = tuple(c.candidate_id for c in again.candidates[pid])
    assert len(set(ids)) == 3
    result = again.selections[pid]
    assert tuple(m.candidate_id for m in result.matches) == ids
    assert result.sequences[0].candidate_ids == ids[:0:-1]


# @verifies REQ-CACHE-002
@pytest.mark.parametrize("choose_right", [True, False], ids=["one-part", "no-match"])
def test_partial_selection_to_variants(scene: Inputs, choose_right: bool) -> None:
    class PartialAdapter(PartsAdapter):
        def evaluate(self, query: QwenInput, png: Mapping[str, bytes]) -> Selection:
            result = super().evaluate(query, png)
            return Selection(result.matches[1:2] if choose_right else (), ())

    rows = scene[2]
    intervals = tuple(
        PhraseInterval(row.phrase_id, i * 3, i * 3 + 3) for i, row in enumerate(rows)
    )
    for cached in (False, True):
        adapter = PartialAdapter()
        result = select(*scene, RUNTIME, SPEC, adapter.open, expand=split)
        assert result.reused == (2 if cached else 0)
        assert adapter.loads == (0 if cached else 1)
        variants = variants_for_intervals(
            rows, intervals, result.candidates, result.selections
        )
        assert variants[-1].empty_reason == "no_candidates"
        for options in variants[:-1]:
            left, right, _ = result.candidates[options.interval.phrase_id]
            assert left.shot_id == right.shot_id
            fragments = [f for v in options.variants for f in v.fragments]
            if choose_right:
                assert options.empty_reason is None
                assert [f.candidate for f in fragments] == [right]
                assert fragments[0].match.core == Frames(1, 3)
            else:
                assert options.empty_reason == "no_match"
                assert not fragments


# @verifies REQ-CACHE-007
# @verifies REQ-RUN-003
def test_stop_before_second_phrase(scene: Inputs) -> None:
    adapter = PartsAdapter()
    error = RuntimeError(scene[2][1].phrase_id)

    def progress(i: int, n: int, pid: str) -> None:
        if i == 2:
            assert pid == error.args[0]
            raise error

    with pytest.raises(RuntimeError) as caught:
        select(*scene, RUNTIME, SPEC, adapter.open, progress=progress, expand=split)
    assert caught.value is error and adapter.exits == 1
    assert len(adapter.requests) == 1
    resumed = select(*scene, RUNTIME, SPEC, adapter.open, expand=split)
    assert (resumed.reused, resumed.evaluated) == (1, 1)


# @verifies REQ-SEL-003
def test_unsplit_answer_not_saved_for_parts(scene: Inputs) -> None:
    with pytest.raises(ValueError, match="оценка"):
        select(*scene, RUNTIME, SPEC, Adapter().open, expand=split)
    assert (
        select(*scene, RUNTIME, SPEC, PartsAdapter().open, expand=split).evaluated == 2
    )
