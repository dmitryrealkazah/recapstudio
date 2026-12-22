import json
import os
import shutil
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from backend.contracts import AnalysisSettings, ModelVersion, Project
from backend.project import (
    Draft,
    admit_video,
    create_project,
    inspect_film,
    open_project,
)
from tests.fixtures.vertical import generate

SETTINGS = AnalysisSettings(
    ModelVersion("synthetic", "1"), 320, "fixed", 2, 4, 8192, 1536, 0.0, 1.0, 42
)


# @verifies REQ-PRJ-001
# @verifies REQ-SEL-004
def test_from_empty_to_complete(tmp_path: Path) -> None:
    directory = tmp_path / "Проект"
    empty = Draft("Серия", 2.5)
    create_project(directory, empty)
    opened = open_project(directory)
    assert opened.draft == empty
    with pytest.raises(ValueError, match="Выберите"):
        opened.draft.require_project()
    film, csv = tmp_path / "серия.MKV", tmp_path / "пересказ.csv"
    film.touch()
    csv.touch()
    opened.save(Draft("Серия", 4.5, film, csv, tmp_path, SETTINGS))
    assert open_project(directory).draft.require_project() == Project(
        film, csv, tmp_path, 4.5, SETTINGS
    )


# @verifies REQ-PRJ-002
# @verifies REQ-RUN-004
def test_move_and_relink_without_reading_film(tmp_path: Path) -> None:
    film = tmp_path / "old.mkv"
    film.touch()
    csv = tmp_path / "text.csv"
    voice = tmp_path / "voice"
    create_project(tmp_path, Draft("A", 1, film, csv, voice, SETTINGS))
    moved = film.rename(tmp_path / "new.mkv")
    project = open_project(tmp_path)
    assert project.unavailable == (film, csv, voice)
    with pytest.raises(ValueError, match="old.mkv"):
        project.draft.require_project()
    csv.touch()
    voice.mkdir()
    project.save(replace(project.draft, film=moved))
    original = Path.open
    descriptor = MagicMock()
    with (
        patch("subprocess.Popen", side_effect=AssertionError),
        patch.object(
            Path,
            "open",
            autospec=True,
            side_effect=lambda path, *args, **kwargs: (
                descriptor if path == moved else original(path, *args, **kwargs)
            ),
        ),
    ):
        restored = open_project(tmp_path)
        assert not restored.unavailable
        assert restored.draft.require_project().film == moved
        assert not descriptor.__enter__.return_value.mock_calls


# @verifies REQ-MDL-004
# @verifies REQ-MDL-005
def test_project_settings_are_local_and_validated(tmp_path: Path) -> None:
    a = create_project(tmp_path / "a", Draft("A", 1, analysis=SETTINGS))
    b = create_project(tmp_path / "b", Draft("B", 2, analysis=SETTINGS))
    other = replace(
        SETTINGS, model=ModelVersion("other", "2"), sampling="other", seed=-1
    )
    b.save(replace(b.draft, analysis=other))
    assert open_project(b.path.parent).draft.analysis == other
    with pytest.raises(ValueError, match="reply_tokens=8192"):
        a.save(replace(a.draft, analysis=replace(SETTINGS, reply_tokens=8192)))
    assert open_project(a.path.parent).draft.analysis == SETTINGS
    data = json.loads(a.path.read_bytes())
    data["project"]["analysis"]["image_long_side_px"] = -4
    a.path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="image_long_side_px=-4"):
        open_project(a.path.parent)


# @verifies REQ-OUT-005
def test_no_overwrites(tmp_path: Path) -> None:
    file = tmp_path / "project.json"
    csv = tmp_path / "text.csv"
    csv.write_bytes(b"author")
    os.link(csv, file)
    with pytest.raises(FileExistsError):
        create_project(tmp_path, Draft("A", 1))
    assert file.read_bytes() == csv.read_bytes() == b"author"
    file.unlink()
    project = create_project(tmp_path, Draft("A", 1, csv=csv))
    project.save(replace(project.draft, radius_seconds=2))
    with pytest.raises(ValueError, match="изменился"):
        project.save(project.draft)
    assert open_project(tmp_path).draft.radius_seconds == 2
    file.unlink()
    other = create_project(tmp_path, Draft("B", 3))
    with pytest.raises(ValueError, match="изменился"):
        project.save(project.draft)
    assert open_project(tmp_path).draft == other.draft
    assert csv.read_bytes() == b"author"


media = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="Нужны FFmpeg и FFprobe",
)


# @verifies REQ-OUT-005
@media
def test_vertical_sources_unchanged(tmp_path: Path) -> None:
    project = generate(tmp_path).project
    paths = (project.film, project.csv, *project.voice_dir.iterdir())
    originals = [path.read_bytes() for path in paths]
    directory = tmp_path / "project"
    draft = Draft(
        "T01",
        project.radius_seconds,
        project.film,
        project.csv,
        project.voice_dir,
        project.analysis,
    )
    create_project(directory, draft)
    for _ in range(2):
        state = open_project(directory)
        assert state.draft.require_project() == project
        assert len(admit_video(project.film).pts) == 125
        state.save(state.draft)
    assert [path.read_bytes() for path in paths] == originals


def _generate(path: Path, rate: str, *options: str) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=64x64:r={rate}:d=6",
            "-f",
            "lavfi",
            "-i",
            "sine=d=8",
            "-map",
            "1:a",
            "-map",
            "0:v",
            "-c:a",
            "pcm_s16le",
            "-c:v",
            "libx264",
            "-bf",
            "3",
            "-output_ts_offset",
            "0.456",
            *options,
            str(path),
        ],
        check=True,
    )


# @verifies REQ-PRJ-003
# @verifies REQ-OUT-005
@media
@pytest.mark.parametrize(
    "rate,timeline,count",
    [
        ("25", "25", 150),
        ("24000/1001", "24000/1001", 144),
        ("2997/125", "24000/1001", 144),
    ],
)
def test_grid_with_audio_first_and_b_frames(
    tmp_path: Path, rate: str, timeline: str, count: int
) -> None:
    path = tmp_path / "Фильм 1.mkv"
    _generate(path, rate)
    original = path.read_bytes()
    result = admit_video(path)
    source = result.film.source
    assert source.stream_index == 1
    assert source.fps == Fraction(rate)
    assert result.timeline_fps == Fraction(timeline)
    assert len(result.pts) == count
    assert result.pts[0] == source.start_pts > 0
    assert result.duration_seconds == count / Fraction(rate)
    assert (
        abs(result.film.duration_seconds - result.duration_seconds) <= source.time_base
    )
    for i, pts in enumerate(result.pts):
        assert (
            abs((pts - source.start_pts) * source.time_base - i / source.fps)
            <= source.time_base / 2
        )
    assert path.read_bytes() == original


# @verifies REQ-CACHE-003
@media
def test_fast_identity_and_replacement(tmp_path: Path) -> None:
    path = tmp_path / "film.mkv"
    _generate(path, "25")
    with patch("subprocess.run", wraps=subprocess.run) as probe:
        first = inspect_film(path)
        assert probe.call_count == 1
        args = probe.call_args.args[0]
        assert not {"-count_packets", "-show_packets", "-show_frames"} & set(args)
        assert not any("packet=" in arg for arg in args)
    assert first == inspect_film(path)
    assert first.source.size_bytes == path.stat().st_size
    assert first.source.mtime_ns == path.stat().st_mtime_ns
    assert first.source.normalized_path == os.path.normcase(str(path.resolve()))
    assert first != inspect_film(path.rename(tmp_path / "moved.mkv"))
    _generate(path, "25", "-pix_fmt", "yuv444p")
    assert first != inspect_film(path)
    with pytest.raises(ValueError, match="yuv444p"):
        admit_video(path)


# @verifies REQ-PRJ-003
@media
def test_vfr_with_supported_average_and_truncation(tmp_path: Path) -> None:
    path = tmp_path / "vfr.mkv"
    _generate(path, "25", "-vf", "select=not(eq(n\\,72))", "-fps_mode", "vfr")
    assert inspect_film(path).source.fps == 25
    with pytest.raises(ValueError, match="вне сетки.*Подготовьте"):
        admit_video(path)
    broken = tmp_path / "broken.mkv"
    _generate(broken, "25")
    broken.write_bytes(broken.read_bytes()[:200000])
    with pytest.raises(ValueError, match="Подготовьте"):
        admit_video(broken)


# @verifies REQ-PRJ-003
@media
def test_no_video(tmp_path: Path) -> None:
    path = tmp_path / "audio.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=d=1",
            "-c:a",
            "pcm_s16le",
            str(path),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="Нет видеопотока.*Подготовьте"):
        admit_video(path)
