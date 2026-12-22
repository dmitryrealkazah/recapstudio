from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from backend.audio.film import prepare_film_audio
from backend.contracts import Source
from backend.project.video import AdmittedVideo, AudioTrack, Film


def _video(path: Path) -> AdmittedVideo:
    fps = Fraction(2997, 125)
    source = Source(str(path), 1, 0, 0, "h264", 32, 32, 1 / fps, 0, 2, fps)
    film = Film(source, "yuv420p", 8, fps, 2, ())
    return AdmittedVideo(film, (0, 1), film.timeline_fps)


# @verifies REQ-AUD-006
def test_reject_wrong_timeline_rate_before_decoding(tmp_path: Path) -> None:
    video = _video(tmp_path / "film.mkv")
    track = AudioTrack(1, "", "", True)
    with pytest.raises(ValueError, match="сетка кадров"):
        prepare_film_audio(
            replace(video, timeline_fps=Fraction(25)), track, tmp_path / "film.wav"
        )
    assert not list(tmp_path.iterdir())


# @verifies REQ-AUD-006
def test_first_frame_over_riff_limit(tmp_path: Path) -> None:
    video = _video(tmp_path / "film.mkv")
    count = (2**32 - 1 - 36) // (2002 * 4) + 1
    source = replace(video.film.source, duration_ticks=count)
    film = replace(video.film, source=source, frame_count=count)
    video = replace(video, film=film, pts=tuple(range(count)))
    with pytest.raises(ValueError, match="RIFF"):
        prepare_film_audio(video, AudioTrack(1, "", "", True), tmp_path / "film.wav")
    assert not list(tmp_path.iterdir())
