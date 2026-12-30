from collections.abc import Callable, Generator, Sequence
from fractions import Fraction

import pytest

from backend.contracts import Source
from backend.contracts.generation import Segment
from backend.generation import story_frames
from backend.project import AdmittedVideo, Film


# @verifies REQ-GEN-004
@pytest.mark.parametrize(
    ("length", "count"),
    [
        (1, 1),
        (25, 1),
        (26, 2),
        (75, 2),
        (76, 3),
        (150, 3),
        (151, 4),
        (250, 4),
        (251, 6),
        (1500, 30),
    ],
)
def test_centres_of_each_shot(length: int, count: int) -> None:
    samples = list(story_frames._samples(7, 7 + length, Fraction(25)))
    assert len(samples) == count
    left = 7
    for frame, end in samples:
        assert left <= frame < end
        assert abs(2 * frame - left - end) <= 1
        left = end
    assert left == 7 + length


# @verifies REQ-GEN-005
def test_pts_chunk_boundary_and_audio_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    fps = Fraction(25)
    source = Source("film", 1, 0, 0, "h264", 320, 180, Fraction(1, 320), 800, 1651, fps)
    video = AdmittedVideo(
        Film(source, "yuv420p", 8, fps, None, ()),
        tuple(800 + round(i * 320 / fps) for i in range(129)),
        fps,
    )
    calls = []

    def decode(
        video: AdmittedVideo,
        positions: Sequence[int],
        long_side: int,
        *,
        checkpoint: Callable[[], None],
    ) -> Generator[tuple[int, bytes]]:
        calls.append(len(positions))
        for i in positions:
            yield i, b"png"

    monkeypatch.setattr(story_frames, "decode", decode)
    segments = [
        Segment(segmentId=f"s{i}", startMs=a, endMs=b, text="Звук")
        for i, (a, b) in enumerate(
            [
                (-500, -100),
                (-80, 10),
                (5050, 5119),
                (5119, 5130),
                (5140, 5200),
                (5300, 5400),
            ]
        )
    ]
    samples = [(i, i + 1) for i in range(129)]
    batches = story_frames._batches(
        video, story_frames._groups(samples, (), []), segments, lambda: None
    )
    first = next(batches)
    assert calls == [128]
    assert first.segments == tuple(segments[:2])
    assert first.frames[1].time_ms == 41  # 13 тактов, а не 1/fps
    *silent, before, last = batches
    assert all(not batch.segments for batch in silent)
    assert before.segments == (segments[2],)
    assert last.segments == tuple(segments[3:])
    assert before.end_ms == last.start_ms == 5119
    assert last.end_ms == 5160
    assert calls == [128, 1]
