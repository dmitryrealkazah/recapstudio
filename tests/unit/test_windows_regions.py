import os
from collections.abc import Iterator, Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from backend import shots
from backend.analysis.windows import analyze_windows
from backend.cache import Cache
from backend.contracts import CheckedRegion, Frames, Source
from backend.project import AdmittedVideo, Draft, Film, create_project
from tests.fixtures.vertical import describe


def _decode(
    video: AdmittedVideo, positions: Sequence[int], side: int | None = None
) -> Iterator[tuple[int, bytes]]:
    for frame in positions:
        if side is None:
            yield frame, bytes([255 if 9 <= frame < 16 else 0]) * 3
        else:
            yield frame, b"\x89PNG\r\n\x1a\n" + bytes([frame]) + b"IEND\xaeB`\x82"


# @verifies REQ-CACHE-001
# @verifies REQ-CACHE-006
def test_subtract_overlapping_regions_across_sparse_windows(tmp_path: Path) -> None:
    example = describe(tmp_path)
    p = example.project
    p.csv.touch()
    p.voice_dir.mkdir()
    p.film.write_bytes(b"x")
    opened = create_project(
        tmp_path, Draft("Окна", 0.21, p.film, p.csv, p.voice_dir, p.analysis)
    )
    fps = Fraction(25)
    source = Source(
        os.path.normcase(str(p.film.resolve())),
        1,
        p.film.stat().st_mtime_ns,
        0,
        "h264",
        32,
        18,
        Fraction(1, 1000),
        0,
        1000,
        fps,
    )
    film = Film(source, "yuv420p", 8, fps, 25, ())
    video = AdmittedVideo(film, tuple(range(0, 1000, 40)), fps)
    phrases = tuple(
        replace(row, anchor_ms=t)
        for row, t in zip(example.phrases, (999, 0, 500, 500), strict=True)
    )
    with (
        patch("backend.cache.inspect_film", return_value=film),
        patch.object(shots, "decode", _decode),
    ):
        cache = Cache(opened, video)
        for start, end, cut in ((1, 10, 9), (9, 13, 9), (15, 23, 16)):
            cache.put_region(
                CheckedRegion(
                    source,
                    shots.DETECTOR_VERSION,
                    shots.DETECTOR_SETTINGS,
                    Frames(start, end),
                    (cut,),
                )
            )
        result = analyze_windows(opened, video, phrases)
        assert result.coverage == Fraction(841, 1000)
        assert result.missing == (Frames(0, 1), Frames(13, 15), Frames(23, 25))
        assert result.search == shots.find_shots(
            opened.draft.require_project(), video, phrases
        )
        assert result.search.regions[1].cuts == (9, 16)
        assert analyze_windows(opened, video, ()).coverage == 0
