import json
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import pytest

from backend.contracts import Runtime, Weights
from backend.edit.assembly import Assembly
from backend.edit.subtitles import SubtitleAssembly
from backend.export import export_build
from backend.export.subtitles import export_subtitles
from backend.history import folder, versions
from backend.project import Draft, create_project, open_project
from backend.project.video import admit_video
from backend.script import TextPhrase
from backend.subtitles import layout
from tests.fixtures.vertical import HEIGHT, PHRASE_INTERVALS, WIDTH, generate
from tests.integration.test_project_ipc import Client

pytest_plugins = ("tests.integration.test_project_ipc",)


# @verifies REQ-SEL-004
def test_adaptive_materials(client: Client, tmp_path: Path) -> None:
    path = str(tmp_path / "Проект")
    for bad in (1, 0, "true", None):
        client.call(
            "create",
            path=path,
            name="А",
            radiusSeconds=15,
            adaptiveSearch=bad,
            error="projectError",
        )
    created = client.call(
        "create", path=path, name="А", radiusSeconds=15, adaptiveSearch=True
    )
    assert created["adaptiveSearch"] is True
    fields = {
        "inputRevision": created["inputRevision"],
        "film": "",
        "csv": "",
        "voiceDir": "",
    }
    client.call("materials", **fields, radiusSeconds=10, error="projectError")
    client.call(
        "materials", **fields, radiusSeconds=15, adaptiveSearch=0, error="projectError"
    )
    assert (
        client.call("materials", **fields, radiusSeconds=15)["adaptiveSearch"] is True
    )
    restored = client.call("open", path=path)
    assert restored["adaptiveSearch"] is True
    fields["inputRevision"] = restored["inputRevision"]
    fixed = client.call("materials", **fields, radiusSeconds=2.5, adaptiveSearch=False)
    assert fixed["adaptiveSearch"] is False
    assert open_project(Path(path)).draft.radius_seconds == 2.5
    fields["inputRevision"] = fixed["inputRevision"]
    enabled = client.call("materials", **fields, radiusSeconds=15, adaptiveSearch=True)
    assert enabled["adaptiveSearch"] is True
    assert open_project(Path(path)).draft.adaptive_search is True


# @verifies REQ-SEL-004
def test_old_project_and_invalid_flag(client: Client, tmp_path: Path) -> None:
    path = str(tmp_path)
    state = client.call("create", path=path, name="Б", radiusSeconds=15)
    assert state["adaptiveSearch"] is False
    file = tmp_path / "project.json"
    data = json.loads(file.read_bytes())
    del data["project"]["adaptive_search"]
    file.write_text(json.dumps(data), encoding="utf-8")
    assert client.call("open", path=path)["adaptiveSearch"] is False
    data["project"]["adaptive_search"] = 1
    file.write_text(json.dumps(data), encoding="utf-8")
    client.call("open", path=path, error="projectError")


# @verifies REQ-HIST-005
def test_passes_belong_to_published_version(tmp_path: Path) -> None:
    example = generate(tmp_path)
    source = replace(example.project, radius_seconds=15)
    root = source.film.parent
    project = create_project(root, Draft("История", 15, adaptive_search=True))
    passes = ((15, 4), (30, 2))
    voice = export_build(
        root,
        source,
        Assembly(example.expected, PHRASE_INTERVALS),
        video_frames=125,
        width=WIDTH,
        height=HEIGHT,
        runtime=None,
        started_ns=perf_counter_ns(),
        stage_ms=(),
        cached_phrases=5,
        qwen_requests=1,
        search_passes=passes,
    )
    assert voice.search_passes == passes
    video = admit_video(source.film)
    draft = replace(
        project.draft,
        film=source.film,
        analysis=source.analysis,
        mode="subtitles",
        allow_silent=True,
    )
    phrases = layout(
        (TextPhrase("a", 2, "Старт", 0),), video.timeline_fps, 15, 42, {"a": 0}
    )
    weights = Weights("test", 1, "a" * 64)
    path = export_subtitles(
        root,
        draft,
        SubtitleAssembly((), (), phrases),
        video=video,
        track=None,
        runtime=Runtime(source.analysis.model, weights, weights, "test"),
        started_ns=perf_counter_ns(),
        stage_ms=(),
        cached_phrases=0,
        qwen_requests=0,
        cancelled=lambda: False,
        publish=os.rename,
        search_passes=((15, 1),),
    )
    project = project.save(Draft("История", 5))
    published = versions(project)
    # @verifies REQ-HIST-004
    narration = next(v for v in published if v["mode"] == "narration")
    assert narration["cachedPhrases"] == 5 and narration["qwenRequests"] == 1
    assert {v["mode"]: v["searchPasses"] for v in published} == {
        "narration": [[15, 4], [30, 2]],
        "subtitles": [[15, 1]],
    }
    report = path / "report.json"
    data = json.loads(report.read_bytes())
    saved_phrases = data.pop("phrases")
    del data["search_passes"]
    for legacy in (data, {**data, "search_passes": []}):
        report.write_text(json.dumps(legacy), encoding="utf-8")
        rows = {v["mode"]: v["searchPasses"] for v in versions(project)}
        assert rows["subtitles"] == []
    data["search_passes"] = [[15, 1]]
    report.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        folder(project, path.name)
    data["phrases"] = saved_phrases
    full = [[15, 1], [30, 1], [60, 1], [120, 1]]
    data["search_passes"] = full
    report.write_text(json.dumps(data), encoding="utf-8")
    assert folder(project, path.name) == path
    for bad in (
        None,
        [[15]],
        [[15, True]],
        [[15, -1]],
        [[15.0, 1]],
        [[30, 4], [15, 5]],
        [[30, 1]],
        [[15, 1], [60, 1]],
        [[15, 2]],
        [[15, 1], [30, 0]],
        [[15, 1], [30, 2]],
        [[15, 10**399]],
        [[10**399, 1]],
        [*full, [240, 1]],
    ):
        data["search_passes"] = bad
        report.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            folder(project, path.name)
        assert [v["buildId"] for v in versions(project)] == [voice.build_id]

    narration_report = voice.timeline_file.parent / "report.json"
    narration_data = json.loads(narration_report.read_bytes())
    narration_data["search_passes"] = [[15, 3]]
    narration_report.write_text(json.dumps(narration_data), encoding="utf-8")
    with pytest.raises(ValueError):
        folder(project, voice.build_id)
