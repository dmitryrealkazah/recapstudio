import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from backend.history import folder, versions
from backend.project import Draft, ProjectFile, create_project
from tests.fixtures.vertical import describe


@pytest.fixture
def published(tmp_path: Path) -> tuple[ProjectFile, Path]:
    project = create_project(tmp_path, Draft("История", 3))
    path = tmp_path / "exports" / ("a" * 32)
    path.mkdir(parents=True)
    report = {
        "build_id": path.name,
        "published_at_iso": "2026-01-01T00:00:00+00:00",
        "mode": "subtitles",
        "fps": {"numerator": 25, "denominator": 1},
        "duration_frames": 25,
        "audio_track": {
            "index": 2,
            "language": "rus",
            "title": "Дубляж",
            "is_default": False,
        },
        "issues": [],
        "total_ms": 10,
        "stage_ms": [["export", 3]],
        "qwen_requests": 1,
        "cached_phrases": 0,
        "gap_frames": 0,
        "radius_seconds": 4,
        "analysis": asdict(describe(tmp_path).project.analysis),
        "line_limit": 40,
        "reading_speed": 14,
    }
    (path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (path / "film.wav").touch()
    (path / "captions.srt").touch()
    return project, path


# @verifies REQ-HIST-006
def test_latest_copy_and_track(published: tuple[ProjectFile, Path]) -> None:
    project, path = published
    older, latest = path / "z.drt", path / "a.drt"
    latest.touch()
    older.touch()
    os.utime(older, (100, 100))
    (path.parent / "unfinished").mkdir()
    damaged = path.parent / ("b" * 32)
    damaged.mkdir()
    (damaged / "report.json").write_bytes(b"{")
    (row,) = versions(project)
    assert row["timelineFile"] == str(latest)
    assert row["audioTrack"] == "№2 · rus · Дубляж"
    assert row["issues"] == []


# @verifies REQ-OUT-008
@pytest.mark.parametrize(
    "missing", ["captions.srt", "film.wav", "narration.wav", "timeline.xml"]
)
def test_missing_required_output(
    published: tuple[ProjectFile, Path], missing: str
) -> None:
    project, path = published
    if missing in ("narration.wav", "timeline.xml"):
        report = path / "report.json"
        data = json.loads(report.read_bytes())
        del data["mode"]
        data.update(duration_samples=48000, sample_rate_hz=48000)
        report.write_text(json.dumps(data), encoding="utf-8")
        (path / "narration.wav").touch()
        (path / "timeline.xml").touch()
    assert folder(project, path.name) == path
    (path / missing).unlink()
    with pytest.raises(ValueError):
        folder(project, path.name)
    assert versions(project) == []


# @verifies REQ-HIST-005
@pytest.mark.parametrize("damage", ["null", "missing_model", "revision", "seed"])
def test_invalid_analysis_does_not_hide_other_builds(
    published: tuple[ProjectFile, Path], damage: str
) -> None:
    project, path = published
    broken = shutil.copytree(path, path.parent / ("b" * 32))
    report = broken / "report.json"
    data = json.loads(report.read_bytes())
    data["build_id"] = broken.name
    if damage == "null":
        data["analysis"] = None
    elif damage == "missing_model":
        del data["analysis"]["model"]
    elif damage == "revision":
        del data["analysis"]["model"]["revision"]
    else:
        data["analysis"]["seed"] = "42"
    report.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        folder(project, broken.name)
    (row,) = versions(project)
    assert row["buildId"] == path.name
    assert row["analysis"] == asdict(describe(path).project.analysis)


# @verifies REQ-HIST-002
# @verifies REQ-HIST-003
def test_saved_position_without_gaps(published: tuple[ProjectFile, Path]) -> None:
    project, path = published
    report = path / "report.json"
    data = json.loads(report.read_bytes())
    data["start_timecode"] = "02:00:00:00"
    data["issues"] = [
        {
            "kind": "identity",
            "phrase_id": "007",
            "reason": "Силуэт",
            "timeline": {"start": 10, "end": 18},
            "start_timecode": "02:00:00:10",
            "end_timecode": "02:00:00:18",
        }
    ]
    report.write_text(json.dumps(data), encoding="utf-8")
    (row,) = versions(project)
    assert row["gapFrames"] == 0
    assert row["issues"] == [
        {
            "kind": "identity",
            "phraseId": "007",
            "reason": "Силуэт",
            "startFrame": 10,
            "endFrame": 18,
            "startTimecode": "02:00:00:10",
            "endTimecode": "02:00:00:18",
        }
    ]


# @verifies REQ-HIST-001
def test_only_published_id(published: tuple[ProjectFile, Path]) -> None:
    project, path = published
    for bad in ("", str(path), "../exports/" + path.name, path.name + "/.", "b" * 32):
        with pytest.raises(ValueError):
            folder(project, bad)
    renamed = path.rename(path.parent / ("b" * 32))
    with pytest.raises(ValueError):
        folder(project, renamed.name)
    assert versions(project) == []


# @verifies REQ-OUT-008
@pytest.mark.parametrize(
    "target",
    [
        "exports",
        "build",
        "report.json",
        "film.wav",
        "captions.srt",
        "timeline.drt",
        "hardlink",
    ],
)
def test_links_are_not_publications(
    published: tuple[ProjectFile, Path], target: str
) -> None:
    project, path = published
    original = {
        "exports": path.parent,
        "build": path,
        "hardlink": path / "report.json",
    }.get(target, path / target)
    if target == "timeline.drt":
        original.touch()
    outside = original.rename(project.path.parent / "outside")
    if target == "hardlink":
        original.hardlink_to(outside)
    else:
        directory = outside.is_dir()
        try:
            original.symlink_to(outside, target_is_directory=directory)
        except OSError as exc:
            if sys.platform != "win32" or exc.winerror != 1314:
                raise
            if directory:
                import _winapi

                _winapi.CreateJunction(str(outside), str(original))
                assert original.is_junction()
            else:
                original.hardlink_to(outside)
    with pytest.raises(ValueError):
        folder(project, path.name)
    assert versions(project) == []
