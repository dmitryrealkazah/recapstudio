import os
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest

from backend.cache import cache_size, clear_cache
from backend.cache.files import Files
from backend.project import (
    Draft,
    ProjectFile,
    admit_video,
    create_project,
    open_project,
    video,
)
from backend.project.admission import admit
from tests.fixtures.vertical import ffmpeg


@pytest.fixture
def opened(tmp_path: Path) -> ProjectFile:
    path = tmp_path / "фильм.mkv"
    ffmpeg("-f", "lavfi", "-i", "color=s=64x64:r=25:d=1", "-c:v", "libx264", str(path))
    return create_project(tmp_path, Draft("Тест", 2, path))


# @verifies REQ-CACHE-008
# @verifies REQ-CACHE-009
def test_reopen_and_clear(opened: ProjectFile) -> None:
    path = opened.draft.film
    assert path is not None
    expected = admit_video(path)
    assert admit(opened, Event()) == expected
    root = opened.path.parent
    (entry,) = (root / "cache").glob("*-pts-*.bin")
    assert cache_size(opened).size_bytes == entry.stat().st_size > 0
    with patch.object(video, "_read_pts", side_effect=AssertionError):
        assert admit(open_project(root), Event()) == expected
    assert clear_cache(opened).errors == ()
    assert not entry.exists()
    with patch.object(video, "_read_pts", wraps=video._read_pts) as read:
        assert admit(opened, Event()) == expected
        read.assert_called_once()


# @verifies REQ-CACHE-003
# @verifies REQ-PRJ-003
def test_changed_source(opened: ProjectFile) -> None:
    path = opened.draft.film
    assert path is not None
    original = admit(opened, Event())
    changed = path.stat().st_mtime_ns + 2_000_000_000
    os.utime(path, ns=(changed, changed))
    with patch.object(video, "_read_pts", wraps=video._read_pts) as read:
        current = admit(opened, Event())
        read.assert_called_once()
    assert current != original and current == admit_video(path)
    path.unlink()
    ffmpeg("-f", "lavfi", "-i", "color=s=64x64:r=24:d=1", "-c:v", "libx264", str(path))
    with pytest.raises(ValueError, match="Подготовьте"):
        admit(opened, Event())


@pytest.mark.parametrize("version", ["_FORMAT", "_DETECTOR"])
def test_obsolete_confirmation(opened: ProjectFile, version: str) -> None:
    expected = admit(opened, Event())
    with (
        patch(f"backend.project.admission.{version}", "new"),
        patch.object(video, "_read_pts", wraps=video._read_pts) as read,
    ):
        assert admit(opened, Event()) == expected
        read.assert_called_once()


# @verifies REQ-CACHE-007
@pytest.mark.parametrize("valid_checksum", [False, True])
def test_corrupt_confirmation(opened: ProjectFile, valid_checksum: bool) -> None:
    expected = admit(opened, Event())
    files = Files(opened)
    files.index()
    (key,) = files.keys("pts")
    if valid_checksum:
        files.put(key, b"[0,40]")
    else:
        (entry,) = files.root.glob("*.bin")
        entry.write_bytes(entry.read_bytes()[:-1])
    with patch.object(video, "_read_pts", wraps=video._read_pts) as read:
        assert admit(opened, Event()) == expected
        read.assert_called_once()
        assert admit(opened, Event()) == expected
        read.assert_called_once()


# @verifies REQ-RUN-005
# @verifies REQ-CACHE-007
def test_interrupted_check_is_not_reused(opened: ProjectFile) -> None:
    stop = Event()
    original = video._read_pts

    def interrupt(path: Path, film: video.Film, event: Event) -> tuple[int, ...]:
        pts = original(path, film, event)
        stop.set()
        return pts

    with patch.object(video, "_read_pts", interrupt), pytest.raises(InterruptedError):
        admit(opened, stop)
    assert cache_size(opened).size_bytes == 0
    with patch.object(video, "_read_pts", wraps=original) as read:
        assert len(admit(opened, Event()).pts) == 25
        read.assert_called_once()


# @verifies REQ-CACHE-003
def test_source_changed_during_hit(opened: ProjectFile) -> None:
    admit(opened, Event())
    original = Files.get

    def replace_film(files: Files, key: str) -> bytes | None:
        raw = original(files, key)
        path = opened.draft.film
        assert path is not None
        changed = path.stat().st_mtime_ns + 2_000_000_000
        os.utime(path, ns=(changed, changed))
        return raw

    with (
        patch.object(Files, "get", replace_film),
        pytest.raises(ValueError, match="изменился"),
    ):
        admit(opened, Event())
