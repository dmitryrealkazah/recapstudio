from dataclasses import replace
from pathlib import Path
from subprocess import TimeoutExpired
from unittest.mock import patch

import pytest

from backend.analysis.windows import analyze_windows
from backend.contracts import Frames
from backend.project import (
    Draft,
    ProjectFile,
    admit_video,
    create_project,
    open_project,
)
from backend.script import TextPhrase
from backend.shots.decode import decode
from tests.fixtures.vertical import describe, ffmpeg


def _create(root: Path, fps: str) -> ProjectFile:
    p = describe(root).project
    p.csv.touch()
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"color=black:s=128x72:r={fps}",
        "-frames:v",
        "143",
        "-c:v",
        "libx264",
        str(p.film),
    )
    settings = replace(p.analysis, sampling="dense", images_per_shot=3)
    return create_project(
        root, Draft("Окна", 7, p.film, p.csv, analysis=settings, mode="subtitles")
    )


# @verifies REQ-SEL-001
# @verifies REQ-CACHE-001
@pytest.mark.parametrize("fps", ["25", "24000/1001"])
def test_dense_single_shot(tmp_path: Path, fps: str) -> None:
    _create(tmp_path, fps)
    opened = open_project(tmp_path)
    video = admit_video(describe(tmp_path).project.film)
    rows = (TextPhrase("a", 1, "Начало", 0), TextPhrase("b", 2, "Конец", 5700))
    result = analyze_windows(opened, video, rows)
    assert result.coverage == 1
    assert result.missing == (Frames(0, 143),)
    assert result.search.regions[0].cuts == ()
    for row in rows:
        (candidate,) = result.search.candidates[row.phrase_id]
        assert candidate.available == Frames(0, 143)
        assert candidate.shot_id == "s0"
        assert [i.frame for i in candidate.images] == [
            7,
            23,
            39,
            55,
            71,
            87,
            103,
            119,
            135,
        ]
    assert len(result.search.png) == 9


# @verifies REQ-CACHE-006
def test_dense_shrink_across_71_frames(tmp_path: Path) -> None:
    opened = _create(tmp_path, "25")
    video = admit_video(describe(tmp_path).project.film)
    rows = (TextPhrase("a", 1, "Начало", 0),)
    settings = replace(opened.draft.require_analysis(), images_per_shot=2)
    for length, expected in ((72, [9, 27, 45, 63]), (71, [17, 53]), (1, [0])):
        opened = opened.save(
            replace(opened.draft, radius_seconds=length / 25, analysis=settings)
        )
        result = analyze_windows(opened, video, rows)
        assert result.missing == ((Frames(0, 72),) if length == 72 else ())
        (shot,) = result.search.candidates["a"]
        assert shot.available == Frames(0, length)
        assert [i.frame for i in shot.images] == expected


# @verifies REQ-PRJ-006
# @verifies REQ-MDL-004
def test_dense_modes_and_resolution(tmp_path: Path) -> None:
    opened = _create(tmp_path, "25")
    example = describe(tmp_path)
    video = admit_video(example.project.film)
    row = example.phrases[0]
    rows = (TextPhrase(row.phrase_id, row.csv_line, row.text, row.anchor_ms),)
    with patch("backend.project.audio_tracks", side_effect=AssertionError):
        first = analyze_windows(opened, video, rows)
    opened.save(replace(opened.draft, mode="narration"))
    opened = open_project(tmp_path)
    settings = opened.draft.require_analysis()
    assert settings.sampling == "dense" and opened.draft.voice_dir is None
    again = analyze_windows(opened, video, (row,))
    assert again.search == first.search and again.reused_png == 9
    opened.save(
        replace(opened.draft, analysis=replace(settings, image_long_side_px=64))
    )
    resized = analyze_windows(open_project(tmp_path), video, (row,))
    assert not resized.missing and not resized.reused_png
    assert resized.search.png != first.search.png


# @verifies REQ-MDL-005
def test_require_analysis_before_scan(tmp_path: Path) -> None:
    opened = _create(tmp_path, "25")
    video = admit_video(describe(tmp_path).project.film)
    settings = opened.draft.require_analysis()
    with patch("backend.analysis.windows.Cache", side_effect=AssertionError):
        for analysis, error in (
            (None, "настройки"),
            (replace(settings, sampling="bad"), "sampling='bad'"),
        ):
            changed = opened.save(replace(opened.draft, analysis=analysis))
            with pytest.raises(ValueError, match=error):
                analyze_windows(changed, video, ())
            opened = changed


# @verifies REQ-CACHE-002
# @verifies REQ-CACHE-007
def test_resume_dense_after_checkpoint(tmp_path: Path) -> None:
    opened = _create(tmp_path, "25")
    video = admit_video(describe(tmp_path).project.film)
    rows = (TextPhrase("a", 1, "Начало", 0),)

    def stop_after_png() -> None:
        if any((tmp_path / "cache").glob("*png-*.bin")):
            raise InterruptedError

    with pytest.raises(InterruptedError):
        analyze_windows(opened, video, rows, checkpoint=stop_after_png)
    resumed = analyze_windows(open_project(tmp_path), video, rows)
    assert not resumed.missing and resumed.reused_png == 1
    assert len(resumed.search.png) == 9


# @verifies REQ-RUN-005
def test_stop_during_ffmpeg(tmp_path: Path) -> None:
    _create(tmp_path, "25")
    video = admit_video(describe(tmp_path).project.film)

    def stop() -> None:
        raise InterruptedError

    with patch("backend.shots.decode.subprocess.Popen") as popen:
        process = popen.return_value.__enter__.return_value
        process.wait.side_effect = TimeoutExpired("ffmpeg", 0.2)
        process.poll.return_value = None
        with pytest.raises(InterruptedError):
            next(decode(video, range(143), checkpoint=stop))
        process.kill.assert_called_once()
        popen.return_value.__exit__.assert_called_once()
