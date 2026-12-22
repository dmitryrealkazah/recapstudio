from fractions import Fraction

from backend.contracts import Frames, Source
from backend.project import AdmittedVideo, Film
from backend.shots import _frames, _sample


# @verifies REQ-SEL-001
def test_rounded_pts_and_exact_source_end() -> None:
    fps = Fraction(2997, 125)
    source = Source(
        "film", 1, 0, 0, "h264", 320, 180, Fraction(1, 1000), 800, 125000, fps
    )
    video = AdmittedVideo(
        Film(source, "yuv420p", 8, fps, None, ()),
        tuple(800 + round(i * 1000 / fps) for i in range(2997)),
        Fraction(24000, 1001),
    )
    # Начала кадров: 0, 42, 83 мс. По сетке fps оба края дали бы другой ответ.
    assert _frames(video, Fraction(42, 1000), Fraction(83, 1000)) == Frames(1, 2)
    assert _frames(video, Fraction(43, 1000), Fraction(83, 1000)) is None
    assert _frames(video, Fraction(12499, 100), Fraction(125)) is None
    assert _frames(video, Fraction(12495, 100), Fraction(125)) == Frames(2996, 2997)
    assert _frames(video, Fraction(0), Fraction(1249999, 10000)) == Frames(0, 2996)


def test_fixed_sampling_keeps_unique_ordered_positions() -> None:
    assert _sample(Frames(34, 36), 35, 10) == [34, 35]
    assert _sample(Frames(34, 35), 70, 5) == [34]
    assert _sample(Frames(34, 90), 40, 1) == [40]
    assert _sample(Frames(34, 90), 100, 1) == [89]
    assert _sample(Frames(34, 90), 87, 4) == [34, 52, 87, 89]
