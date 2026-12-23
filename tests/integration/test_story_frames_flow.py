import struct
import tempfile
from pathlib import Path
from threading import Event

import pytest

from backend.contracts.generation import Segment, Transcript
from backend.generation.story_frames import story_batches
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg


def _film(path: Path) -> None:
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "anullsrc=d=52",
        "-itsoffset",
        "3.2",
        "-f",
        "lavfi",
        "-i",
        "color=red:s=640x360:r=25:d=0.08[a];"
        "color=blue:s=640x360:r=25:d=48[b];[a][b]concat=n=2:v=1:a=0",
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-c:a",
        "pcm_s16le",
        "-c:v",
        "libx264",
        str(path),
    )


def _transcript() -> Transcript:
    return Transcript(
        bundleId="speech",
        revision="1",
        transcriptId="t",
        title="Тест",
        streamIndex=0,
        segments=[Segment(segmentId="s1", startMs=14000, endMs=14160, text="Стой!")],
    )


# @verifies REQ-GEN-004
# @verifies REQ-GEN-005
def test_short_cut_long_silent_shot_and_offset(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    _film(film)
    project = create_project(tmp_path, Draft("Серия", 5, film))
    transcript = _transcript()
    with story_batches(project, transcript, Event()) as (total, batches):
        assert total == 4
        groups = list(batches)
    assert [(g.start_ms, g.end_ms) for g in groups] == [
        (0, 14080),
        (14080, 30080),
        (30080, 46080),
        (46080, 48080),
    ]
    assert [g.segments for g in groups] == [(), tuple(transcript["segments"]), (), ()]
    assert [len(g.frames) for g in groups] == [8, 8, 8, 1]
    frames = [f for g in groups for f in g.frames]
    assert [(f.frame_id, f.time_ms) for f in frames] == [
        (f"f{i}", i * 40) for i in (1, *range(27, 1202, 50))
    ]
    assert frames[0].png != frames[1].png
    assert all(struct.unpack(">II", f.png[16:24]) == (512, 288) for f in frames)


# @verifies REQ-GEN-002
# @verifies REQ-GEN-015
def test_stop_releases_local_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = tmp_path / "film.mkv"
    _film(film)
    csv = tmp_path / "selected.csv"
    csv.write_bytes(b"untouched")
    project = create_project(tmp_path, Draft("Серия", 5, film, csv))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    stop = Event()
    with (
        pytest.raises(InterruptedError),
        story_batches(project, _transcript(), stop) as (_, batches),
    ):
        assert next(batches).frames[0].png.startswith(b"\x89PNG")
        assert list(scratch.iterdir())
        stop.set()
        next(batches)
        pytest.fail("После отмены выдана ещё одна группа")
    assert not list(scratch.iterdir())
    assert csv.read_bytes() == b"untouched"
