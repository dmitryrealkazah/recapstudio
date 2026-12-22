import os
from collections.abc import Iterator, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest

from backend import shots
from backend.analysis.windows import analyze_windows
from backend.contracts import Frames, Project
from backend.project import (
    AdmittedVideo,
    Draft,
    ProjectFile,
    admit_video,
    create_project,
    open_project,
)
from backend.shots.decode import decode
from tests.fixtures.vertical import describe, ffmpeg, generate


def _create(p: Project, radius: float) -> ProjectFile:
    return create_project(
        p.film.parent, Draft("Окна", radius, p.film, p.csv, p.voice_dir, p.analysis)
    )


# @verifies REQ-CACHE-001
# @verifies REQ-CACHE-006
def test_sparse_extension_and_cut_on_seam(tmp_path: Path) -> None:
    example = describe(tmp_path)
    p = example.project
    p.csv.touch()
    p.voice_dir.mkdir()
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=black:s=32x18:r=25:d=1200",
        "-vf",
        "drawbox=color=white:t=fill:enable='gte(n,2950)'",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-g",
        "50",
        str(p.film),
    )
    video = admit_video(p.film)
    opened = _create(p, 10)
    far, a, b = (
        replace(phrase, anchor_ms=t * 1000)
        for phrase, t in zip(example.phrases, (900, 100, 108))
    )
    first = analyze_windows(opened, video, (far, a, b))
    assert first.coverage == Fraction(48, 1200)
    assert first.missing == (Frames(2250, 2950), Frames(22250, 22750))
    assert all(not region.cuts for region in first.search.regions)
    final = far, a, replace(b, anchor_ms=120000)
    with patch.object(shots, "decode", wraps=decode) as read:
        second = analyze_windows(open_project(tmp_path), video, final)
    assert second.coverage == Fraction(60, 1200)
    assert second.missing == (Frames(2950, 3250),)
    assert [c.args[1] for c in read.call_args_list] == [
        range(2948, 3251),
        [2750, 2950, 3249],
    ]
    assert second.reused_png == 5
    assert second.search.regions[0].cuts == (2950,)
    assert list(second.search.candidates) == ["001", "002", "003"]
    assert second.search == shots.find_shots(
        opened.draft.require_project(), video, final
    )


# @verifies REQ-SEL-001
# @verifies REQ-CACHE-006
def test_narrow_inside_old_map_and_move(tmp_path: Path) -> None:
    example = generate(tmp_path)
    p = example.project
    video = admit_video(p.film)
    opened = _create(p, 5)
    analyze_windows(opened, video, example.phrases)
    opened = opened.save(replace(opened.draft, radius_seconds=0.1))
    phrases = tuple(
        replace(row, anchor_ms=t)
        for row, t in zip(example.phrases, (4999, 1600, 1800, 0), strict=True)
    )
    result = analyze_windows(opened, video, phrases)
    assert result.coverage == Fraction(601, 5000)
    assert not result.missing
    assert result.search == shots.find_shots(
        opened.draft.require_project(), video, phrases
    )
    assert result.search.candidates["001"][0].shot_id == "s123"
    moved = (replace(phrases[0], anchor_ms=4000), *phrases[1:])
    with patch.object(shots, "decode", wraps=decode) as read:
        again = analyze_windows(opened, video, moved)
    read.assert_called_once_with(video, [98, 101], 320)
    assert again.search == shots.find_shots(
        opened.draft.require_project(), video, moved
    )
    opened = opened.save(replace(opened.draft, radius_seconds=0.001))
    tiny = analyze_windows(opened, video, phrases)
    assert tiny.coverage == Fraction(7, 5000)
    assert not tiny.search.regions and not tiny.search.png


# @verifies REQ-CACHE-002
# @verifies REQ-CACHE-007
def test_restart_png_damage_settings_and_source(tmp_path: Path) -> None:
    example = generate(tmp_path)
    p, phrases = example.project, example.phrases
    video = admit_video(p.film)
    opened = _create(p, 2)

    def interrupt(
        v: AdmittedVideo, positions: Sequence[int], side: int | None = None
    ) -> Iterator[tuple[int, bytes]]:
        for pair in decode(v, positions, side):
            yield pair
            if side:
                raise InterruptedError

    with patch.object(shots, "decode", interrupt), pytest.raises(InterruptedError):
        analyze_windows(opened, video, phrases)
    opened = open_project(opened.path.parent)
    resumed = analyze_windows(opened, video, phrases)
    assert resumed.reused_png == 1 and not resumed.missing
    assert resumed.search == shots.find_shots(p, video, phrases)
    with patch.object(shots, "decode", side_effect=AssertionError):
        hit = analyze_windows(opened, video, phrases)
    assert hit.reused_png == len(resumed.search.png)
    assert hit.search == resumed.search

    root = opened.path.parent / "cache"
    for kind in ("png", "cuts"):
        path = next(root.glob(f"*{kind}-*.bin"))
        path.write_bytes(path.read_bytes()[:-1])
    repaired = analyze_windows(opened, video, phrases)
    assert repaired.search == resumed.search
    assert repaired.reused_png == hit.reused_png - 1
    assert repaired.missing == (Frames(0, 125),)
    settings = replace(p.analysis, image_long_side_px=64)
    opened = opened.save(replace(opened.draft, analysis=settings))
    scaled = analyze_windows(opened, video, phrases)
    assert not scaled.missing and not scaled.reused_png
    assert scaled.search == shots.find_shots(
        replace(p, analysis=settings), video, phrases
    )
    stat = p.film.stat()
    os.utime(p.film, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    with pytest.raises(ValueError, match="допуск"):
        analyze_windows(opened, video, phrases)
    fresh = analyze_windows(opened, admit_video(p.film), phrases)
    assert fresh.missing == (Frames(0, 125),) and not fresh.reused_png


# @verifies REQ-CACHE-007
# @verifies REQ-CACHE-006
def test_interrupt_second_gap_at_flash(tmp_path: Path) -> None:
    example = describe(tmp_path)
    p = example.project
    p.csv.touch()
    p.voice_dir.mkdir()
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=black:s=64x36:r=25:d=5",
        "-vf",
        "drawbox=color=white:t=fill:enable='eq(n,49)'",
        "-c:v",
        "libx264",
        str(p.film),
    )
    video = admit_video(p.film)
    opened = _create(p, 0.5)
    phrases = (replace(example.phrases[0], anchor_ms=1500),)
    old = analyze_windows(opened, video, phrases)
    assert old.missing == (Frames(25, 50),)
    assert not old.search.regions[0].cuts
    opened = opened.save(replace(opened.draft, radius_seconds=5))

    def interrupt(
        v: AdmittedVideo, positions: Sequence[int], side: int | None = None
    ) -> Iterator[tuple[int, bytes]]:
        if positions[0] == 48:
            raise InterruptedError
        yield from decode(v, positions, side)

    with patch.object(shots, "decode", interrupt), pytest.raises(InterruptedError):
        analyze_windows(opened, video, phrases)
    resumed = analyze_windows(open_project(tmp_path), video, phrases)
    assert resumed.missing == (Frames(50, 125),)
    assert not resumed.search.regions[0].cuts
    assert resumed.search == shots.find_shots(
        opened.draft.require_project(), video, phrases
    )
    with patch.object(shots, "DETECTOR_VERSION", "new"):
        changed = analyze_windows(opened, video, phrases)
    assert changed.missing == (Frames(0, 125),)
    assert changed.reused_png == len(resumed.search.png)
