import os
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter_ns

from backend.contracts import Frames, Issue, Runtime, Weights
from backend.edit.assembly import Assembly
from backend.edit.subtitles import SubtitleAssembly
from backend.export import export_build
from backend.export.subtitles import export_subtitles
from backend.history import folder, versions
from backend.project import Draft, create_project
from backend.project.video import admit_video
from backend.script import TextPhrase
from backend.subtitles import layout
from tests.fixtures.vertical import HEIGHT, PHRASE_INTERVALS, WIDTH, ffmpeg, generate


# @verifies REQ-HIST-001
# @verifies REQ-OUT-008
def test_published_versions_survive_project_changes(tmp_path: Path) -> None:
    example = generate(tmp_path)
    root = example.project.film.parent
    project = create_project(root, Draft("История", 2, csv=example.project.csv))
    assert versions(project) == []
    voice = export_build(
        root,
        example.project,
        Assembly(example.expected, PHRASE_INTERVALS),
        video_frames=125,
        width=WIDTH,
        height=HEIGHT,
        runtime=None,
        started_ns=perf_counter_ns(),
        stage_ms=(),
        cached_phrases=0,
        qwen_requests=0,
    )
    film = root / "другой.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=s=32x32:r=24000/1001:d=3",
        "-c:v",
        "libx264",
        str(film),
    )
    video = admit_video(film)
    settings = replace(example.project.analysis, seed=10)
    draft = Draft(
        "История",
        8,
        film,
        analysis=settings,
        mode="subtitles",
        reading_speed=20,
        line_limit=5,
        allow_silent=True,
    )
    project = project.save(draft)
    phrases = layout(
        (TextPhrase("a", 2, "Старт", 0), TextPhrase("b", 3, "Быстрее! Стоп!", 0)),
        video.timeline_fps,
        20,
        5,
        {"a": 24, "b": 1},
    )
    identity = Issue("identity", "a", Frames(0, 4), "Не видно лица")
    weights = Weights("test", 1, "a" * 64)
    path = export_subtitles(
        root,
        draft,
        SubtitleAssembly((), (identity,), phrases),
        video=video,
        track=None,
        runtime=Runtime(settings.model, weights, weights, "test"),
        started_ns=perf_counter_ns() - 3_000_000,
        stage_ms=(("search", 3),),
        cached_phrases=1,
        qwen_requests=4,
        cancelled=lambda: False,
        publish=lambda pending, final: os.rename(pending, final),
    )
    project = project.save(Draft("История", 20))
    example.project.csv.write_text("заменён", encoding="utf-8")
    film.unlink()
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    shutil.rmtree(cache)
    current, old = versions(project)
    assert old["buildId"] == voice.build_id
    assert folder(project, voice.build_id) == voice.timeline_file.parent
    assert old["timelineFile"] == str(voice.timeline_file)
    assert old["durationSeconds"] == voice.duration_samples / voice.sample_rate_hz
    assert old["publishedAt"] == voice.published_at_iso
    assert current["folder"] == str(folder(project, path.name)) == str(path)
    assert current["timelineFile"] is None
    assert current["durationSeconds"] == 25 * 1001 / 24000
    assert not {"clips", "phrases", "film"} & current.keys()

    # @verifies REQ-HIST-005
    # @verifies REQ-HIST-006
    assert old["mode"] == "narration" and old["readingSpeed"] is None
    assert old["analysis"] == asdict(example.project.analysis)
    assert old["radiusSeconds"] == 2
    assert current["analysis"] == asdict(settings) and current["radiusSeconds"] == 8
    assert current["mode"] == "subtitles" and current["audioTrack"] is None
    assert current["readingSpeed"] == 20 and current["lineLimit"] == 5

    # @verifies REQ-HIST-004
    stages = current["stageMs"]
    assert isinstance(stages, dict) and stages["search"] == 3
    assert isinstance(current["totalMs"], int) and current["totalMs"] >= 3
    assert (current["cachedPhrases"], current["qwenRequests"]) == (1, 4)
    assert current["gapFrames"] == 0 and old["gapFrames"] == 10

    # @verifies REQ-HIST-002
    # @verifies REQ-OUT-004
    assert old["issues"] == [
        {
            "kind": "gap",
            "phraseId": "003",
            "startFrame": 66,
            "endFrame": 76,
            "startTimecode": "01:00:02:16",
            "endTimecode": "01:00:03:01",
            "reason": example.expected.issues[0].reason,
        }
    ]
    # @verifies REQ-OUT-006
    issues = current["issues"]
    assert isinstance(issues, list)
    check, shortened, subtitle = issues
    assert check == {
        "kind": "identity",
        "phraseId": "a",
        "startFrame": 0,
        "endFrame": 4,
        "startTimecode": "01:00:00:00",
        "endTimecode": "01:00:00:04",
        "reason": "Не видно лица",
    }
    # @verifies REQ-OUT-010
    assert shortened["kind"] == "shortened" and shortened["phraseId"] == "b"
    for seconds in (phrases[1].target_seconds, phrases[1].actual_seconds):
        assert str(float(seconds)) in shortened["reason"]
    # @verifies REQ-OUT-013
    # @verifies REQ-HIST-003
    assert current["fps"] == "24000/1001"
    assert subtitle["kind"] == "subtitle" and subtitle["phraseId"] == "b"
    assert subtitle["reason"] == "; ".join(phrases[1].cues[0].warnings)
    assert subtitle["startTimecode"] == shortened["startTimecode"] == "01:00:01:00"
    assert subtitle["endTimecode"] == shortened["endTimecode"] == "01:00:01:01"
