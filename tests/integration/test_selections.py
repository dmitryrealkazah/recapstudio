from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest

from backend.analysis.selections import Evaluate, RequestSpec, select
from backend.analysis.windows import analyze_windows
from backend.audio import prepare_voice
from backend.cache import Cache
from backend.contracts import (
    Frames,
    Match,
    ModelVersion,
    Phrase,
    PromptLine,
    QwenInput,
    Runtime,
    Selection,
    Sequence,
    Weights,
)
from backend.project import (
    AdmittedVideo,
    Draft,
    ProjectFile,
    admit_video,
    create_project,
    open_project,
)
from backend.script import load_script
from tests.fixtures.vertical import generate

RUNTIME = Runtime(
    ModelVersion("synthetic", "1"),
    Weights("text.gguf", 1, "a" * 64),
    Weights("mmproj.gguf", 2, "b" * 64),
    "test-build",
)
SPEC = RequestSpec("test", (("limit", "2"),), "Выбери планы", "{}")
type Inputs = tuple[ProjectFile, AdmittedVideo, tuple[Phrase, ...]]


@pytest.fixture
def inputs(tmp_path: Path) -> Inputs:
    p = generate(tmp_path).project
    opened = create_project(
        p.film.parent, Draft("Подбор", 0.8, p.film, p.csv, p.voice_dir, p.analysis)
    )
    video = admit_video(p.film)
    phrases = load_script(p.csv, p.voice_dir, video.duration_seconds)
    return opened, video, phrases


class Adapter:
    def __init__(self) -> None:
        self.loads = self.exits = 0
        self.requests: list[QwenInput] = []

    @contextmanager
    def open(self) -> Iterator[Evaluate]:
        self.loads += 1
        try:
            yield self.evaluate
        finally:
            self.exits += 1

    def evaluate(self, query: QwenInput, png: Mapping[str, bytes]) -> Selection:
        self.requests.append(query)
        assert list(png) == [img.image_id for c in query.candidates for img in c.images]
        matches = []
        for c in query.candidates:
            for img in c.images:
                assert sha256(png[img.image_id]).hexdigest() == img.sha256
            core = Frames(c.images[0].frame, c.images[-1].frame + 1)
            matches.append(Match(c.candidate_id, core, "direct", "irrelevant", "Фон"))
        ids = tuple(m.candidate_id for m in reversed(matches))
        sequences = (Sequence(ids, "Смена фона"),) if len(ids) > 1 else ()
        return Selection(tuple(matches), sequences)


# @verifies REQ-CACHE-004
def test_voice_only(inputs: Inputs, tmp_path: Path) -> None:
    opened, video, phrases = inputs
    first = prepare_voice(phrases, tmp_path / "before.wav")
    search = analyze_windows(opened, video, phrases).search
    adapter = Adapter()
    initial = select(opened, video, phrases, search, RUNTIME, SPEC, adapter.open)
    assert initial.evaluated == len(adapter.requests) == 4
    assert adapter.loads == adapter.exits == 1

    phrases[0].recording.write_bytes(phrases[2].recording.read_bytes())
    opened = open_project(phrases[0].recording.parent.parent)
    p = opened.draft.require_project()
    video = admit_video(p.film)
    phrases = load_script(p.csv, p.voice_dir, video.duration_seconds)
    assert prepare_voice(phrases, tmp_path / "after.wav").intervals != first.intervals
    adapter = Adapter()
    with patch("backend.shots.decode", side_effect=AssertionError):
        search = analyze_windows(opened, video, phrases).search
        again = select(opened, video, phrases, search, RUNTIME, SPEC, adapter.open)
    assert again.reused == 4 and again.selections == initial.selections
    assert not adapter.requests and adapter.loads == 0


# @verifies REQ-CACHE-005
def test_edit_insert_delete_reorder(inputs: Inputs) -> None:
    opened, video, phrases = inputs
    a, b, c, d = (
        replace(p, text=t, anchor_ms=1200) for p, t in zip(phrases, "ABCD", strict=True)
    )
    x = replace(a, phrase_id="005", text="X", anchor_ms=500)

    def run(rows: tuple[Phrase, ...], expected: str) -> list[QwenInput]:
        adapter = Adapter()
        search = analyze_windows(opened, video, rows).search
        result = select(opened, video, rows, search, RUNTIME, SPEC, adapter.open)
        assert [q.target.text for q in adapter.requests] == list(expected)
        assert list(result.selections) == [p.phrase_id for p in rows]
        for pid, selection in result.selections.items():
            ids = tuple(c.candidate_id for c in search.candidates[pid])
            assert tuple(m.candidate_id for m in selection.matches) == ids
            if len(ids) > 1:
                assert selection.sequences[0].candidate_ids == ids[::-1]
        return adapter.requests

    initial = run((a, b, c, d), "ABCD")
    assert initial[1].previous == PromptLine("A", 1200)
    assert initial[1].following == PromptLine("C", 1200)
    run((a, replace(b, text="Z"), c, d), "AZC")
    # X расширяет окно влево: у D меняются оба ID T05, но не вход Qwen.
    shifted = replace(d, csv_line=6, phrase_id="006")
    run((x, a, b, c, shifted), "XA")
    run((a, c, d), "AC")
    run((a, c, b, d), "CBD")
    run((a, b, c, d), "")


# @verifies REQ-CACHE-006
def test_anchor_window_and_images(inputs: Inputs) -> None:
    opened, video, phrases = inputs
    rows = tuple(replace(p, anchor_ms=1200) for p in phrases)
    search = analyze_windows(opened, video, rows).search
    select(opened, video, rows, search, RUNTIME, SPEC, Adapter().open)
    moved = (rows[0], replace(rows[1], anchor_ms=1240), *rows[2:])
    changed = analyze_windows(opened, video, moved).search
    result = select(opened, video, moved, changed, RUNTIME, SPEC, Adapter().open)
    assert (result.reused, result.evaluated) == (1, 3)
    opened = opened.save(replace(opened.draft, radius_seconds=0.4))
    narrow = analyze_windows(opened, video, rows).search
    assert (
        select(opened, video, rows, narrow, RUNTIME, SPEC, Adapter().open).evaluated
        == 4
    )
    pid = rows[0].phrase_id
    (candidate,) = narrow.candidates[pid]
    narrow.candidates[pid] = (replace(candidate, images=candidate.images[:1]),)
    assert (
        select(opened, video, rows, narrow, RUNTIME, SPEC, Adapter().open).evaluated
        == 1
    )
    narrow.png[candidate.images[0].image_id] = b"damaged"
    with pytest.raises(ValueError, match="изображение"):
        select(opened, video, rows, narrow, RUNTIME, SPEC, Adapter().open)
    opened = opened.save(replace(opened.draft, radius_seconds=0.001))
    empty = analyze_windows(opened, video, rows).search
    adapter = Adapter()
    skipped = select(opened, video, rows, empty, RUNTIME, SPEC, adapter.open)
    assert skipped.skipped == tuple(p.phrase_id for p in rows)
    assert not skipped.selections and adapter.loads == 0


# @verifies REQ-CACHE-005
def test_versions_and_settings(inputs: Inputs) -> None:
    opened, video, phrases = inputs
    rows = phrases[:1]
    search = analyze_windows(opened, video, rows).search
    adapter = Adapter()
    for runtime in (
        RUNTIME,
        replace(RUNTIME, language=replace(RUNTIME.language, sha256="c" * 64)),
        replace(RUNTIME, mmproj=replace(RUNTIME.mmproj, sha256="d" * 64)),
        replace(RUNTIME, llama_build="other"),
    ):
        assert select(
            opened, video, rows, search, runtime, SPEC, adapter.open
        ).evaluated
    for spec in (
        replace(SPEC, batching_version="2"),
        replace(SPEC, batching_parameters=()),
        replace(SPEC, instruction="Другая"),
        replace(SPEC, response_schema_json='{"type":"object"}'),
    ):
        assert select(
            opened, video, rows, search, RUNTIME, spec, adapter.open
        ).evaluated
    settings = replace(opened.draft.require_project().analysis, seed=11)
    opened = opened.save(replace(opened.draft, analysis=settings))
    assert select(opened, video, rows, search, RUNTIME, SPEC, adapter.open).evaluated
    assert len(adapter.requests) == adapter.loads == adapter.exits == 9


# @verifies REQ-CACHE-002
# @verifies REQ-CACHE-007
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_last_packet_failure_and_restart(
    inputs: Inputs, error: type[BaseException]
) -> None:
    opened, video, phrases = inputs
    search = analyze_windows(opened, video, phrases).search

    class Interrupted(Adapter):
        def evaluate(self, query: QwenInput, png: Mapping[str, bytes]) -> Selection:
            self.requests.append(query)
            if query.target.text == phrases[1].text:
                self.requests.append(query)
                raise error("Последний пакет")
            return Selection((), ())

    adapter = Interrupted()
    with pytest.raises(error, match="пакет"):
        select(opened, video, phrases, search, RUNTIME, SPEC, adapter.open)
    assert len(adapter.requests) == 3 and adapter.loads == adapter.exits == 1
    retry = Adapter()
    result = select(opened, video, phrases, search, RUNTIME, SPEC, retry.open)
    assert result.selections["001"] == Selection((), ())
    assert [r.target.text for r in retry.requests] == [p.text for p in phrases[1:]]
    assert retry.loads == retry.exits == 1


# @verifies REQ-SEL-003
@pytest.mark.parametrize("invalid", ["id", "frame", "sequence", "missing", "empty"])
def test_invalid_result_is_not_empty(inputs: Inputs, invalid: str) -> None:
    opened, video, phrases = inputs
    rows = (replace(phrases[0], anchor_ms=1200),)
    search = analyze_windows(opened, video, rows).search

    class Invalid(Adapter):
        def evaluate(self, query: QwenInput, png: Mapping[str, bytes]) -> Selection:
            valid = super().evaluate(query, png)
            if invalid == "missing":
                return cast(Selection, None)
            if invalid == "empty":
                return Selection(cast(tuple[Match, ...], []), ())
            first, second = valid.matches
            if invalid == "id":
                first = replace(first, candidate_id="foreign")
            elif invalid == "frame":
                first = replace(first, core=second.core)
            else:
                return Selection(valid.matches, (Sequence(("c0", "foreign"), ""),))
            return Selection((first, second), ())

    adapter = Invalid()
    with pytest.raises(ValueError):
        select(opened, video, rows, search, RUNTIME, SPEC, adapter.open)
    assert adapter.loads == adapter.exits == 1
    assert select(opened, video, rows, search, RUNTIME, SPEC, Adapter().open).evaluated


# @verifies REQ-SEL-003
def test_duplicate_match_rejected_and_cached_duplicate_repaired(inputs: Inputs) -> None:
    opened, video, phrases = inputs
    rows = (replace(phrases[0], anchor_ms=1200),)
    search = analyze_windows(opened, video, rows).search

    def duplicate(result: Selection) -> Selection:
        first = result.matches[0]
        start = first.core.start
        other = replace(first, core=Frames(start, start + 1))
        assert other != first
        return replace(result, matches=(*result.matches, other))

    class Duplicate(Adapter):
        def evaluate(self, query: QwenInput, png: Mapping[str, bytes]) -> Selection:
            return duplicate(super().evaluate(query, png))

    invalid = Duplicate()
    with pytest.raises(ValueError, match="001"):
        select(opened, video, rows, search, RUNTIME, SPEC, invalid.open)
    (query,) = invalid.requests
    assert invalid.loads == invalid.exits == 1
    assert Cache(opened, video).selection(query) is None

    retry = Adapter()
    initial = select(opened, video, rows, search, RUNTIME, SPEC, retry.open)
    assert retry.requests == [query] and initial.evaluated == 1
    cache = Cache(opened, video)
    good = cache.selection(query)
    assert good is not None and len(good.matches) == 2
    bad = duplicate(good)
    cache.put_selection(query, bad)
    assert Cache(opened, video).selection(query) == bad

    repair = Adapter()
    restored = select(opened, video, rows, search, RUNTIME, SPEC, repair.open)
    assert repair.requests == [query] and restored == initial
    assert Cache(opened, video).selection(query) == good
    hit = Adapter()
    again = select(opened, video, rows, search, RUNTIME, SPEC, hit.open)
    assert again.reused == 1 and again.selections == initial.selections
    assert not hit.requests and hit.loads == 0
