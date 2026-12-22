import sys
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest

from backend.contracts import Frames
from backend.project import admit_video
from backend.script import load_script
from backend.shots import find_shots
from tests.fixtures.vertical import describe, ffmpeg, generate


# @verifies REQ-TEXT-001
# @verifies REQ-SEL-001
def test_shared_cut_and_csv_order(tmp_path: Path) -> None:
    project = generate(tmp_path).project
    video = admit_video(project.film)
    phrases = load_script(project.csv, project.voice_dir, video.duration_seconds)
    result = find_shots(project, video, phrases)
    assert list(result.candidates) == ["001", "002", "003", "004"]
    (region,) = result.regions
    assert region.frames == Frames(0, 125)
    assert region.cuts == (40,)
    blue1, red1 = result.candidates["001"]
    (blue2,) = result.candidates["002"]
    red3, blue3 = result.candidates["003"]
    assert blue1.shot_id == blue2.shot_id == blue3.shot_id != red1.shot_id
    assert red1.shot_id == red3.shot_id
    assert blue1.available == Frames(40, 110)
    assert blue2.available == Frames(40, 125)
    assert red1.available == Frames(10, 40)
    assert red3.available == Frames(0, 40)
    assert blue1.images[0] == blue2.images[0]
    for group in result.candidates.values():
        for candidate in group:
            span = candidate.available
            assert [i.frame for i in candidate.images] == [span.start, span.end - 1]
            for image in candidate.images:
                data = result.png[image.image_id]
                assert data.startswith(b"\x89PNG")
                assert sha256(data).hexdigest() == image.sha256

    before, exact = (replace(p, anchor_ms=t) for p, t in zip(phrases, (1599, 1600)))
    near = find_shots(replace(project, radius_seconds=0.16), video, (before, exact))
    assert near.regions[0].cuts == (40,)
    assert near.candidates["001"][0].available == Frames(36, 40)
    assert near.candidates["002"][0].available == Frames(40, 44)
    edge = find_shots(project, video, (phrases[1],))
    assert edge.regions[0].frames == Frames(40, 125)
    assert edge.regions[0].cuts == (40,)


# @verifies REQ-SEL-004
# @verifies REQ-SEL-001
def test_one_radius_touching_sparse_and_empty(tmp_path: Path) -> None:
    example = generate(tmp_path)
    project = replace(example.project, radius_seconds=0.1)
    video = admit_video(project.film)
    phrases = tuple(
        replace(p, anchor_ms=t)
        for p, t in zip(example.phrases, (4999, 1600, 1800, 0), strict=True)
    )
    result = find_shots(project, video, phrases)
    assert [(r.frames, r.cuts) for r in result.regions] == [
        (Frames(0, 2), ()),
        (Frames(38, 47), (40,)),
        (Frames(123, 125), ()),
    ]
    tail, center, next_window, head = result.candidates.values()
    assert head[0].available == Frames(0, 2)
    assert tail[0].available == Frames(123, 125)
    assert center[0].available == Frames(40, 42)
    assert next_window[0].available == Frames(43, 47)
    assert center[0].shot_id == next_window[0].shot_id != tail[0].shot_id
    empty = find_shots(replace(project, radius_seconds=0.001), video, phrases)
    assert empty.regions == () and not empty.png
    assert list(empty.candidates.values()) == [(), (), (), ()]


# @verifies REQ-TEXT-001
@pytest.mark.parametrize(
    ("rate", "delay", "offset", "start_ms", "expected"),
    [
        ("25", "3.2", "0", 3200, [720, 722, 723]),
        ("2997/125", "0", "0.456", 456, [691, 692, 693]),
    ],
)
def test_seek_pts_and_b_frames_match_continuous_decode(
    tmp_path: Path,
    rate: str,
    delay: str,
    offset: str,
    start_ms: int,
    expected: list[int],
) -> None:
    example = describe(tmp_path)
    settings = replace(
        example.project.analysis, images_per_shot=3, image_long_side_px=64
    )
    project = replace(example.project, analysis=settings, radius_seconds=0.08)
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "anullsrc=d=1",
        "-itsoffset",
        delay,
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s=128x72:r={rate}:d=32",
        "-map",
        "0:a",
        "-map",
        "1:v",
        "-c:a",
        "pcm_s16le",
        "-c:v",
        "libx264",
        "-g",
        "50",
        "-bf",
        "3",
        "-x264-params",
        "b-adapt=0",
        "-output_ts_offset",
        offset,
        str(project.film),
    )
    video = admit_video(project.film)
    assert video.film.source.fps == Fraction(rate)
    assert video.pts[0] * video.film.source.time_base * 1000 == start_ms
    phrase = replace(example.phrases[0], anchor_ms=28880)
    result = find_shots(project, video, (phrase,))
    (candidate,) = result.candidates[phrase.phrase_id]
    assert [i.frame for i in candidate.images] == expected
    reference = ffmpeg(
        "-i",
        str(project.film),
        "-vf",
        "scale=64:36,format=rgb24",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "pipe:1",
    )
    size = 64 * 36 * 3
    for image in candidate.images:
        rgb = ffmpeg(
            "-i", "pipe:0", "-f", "rawvideo", "pipe:1", data=result.png[image.image_id]
        )
        assert rgb == reference[image.frame * size : (image.frame + 1) * size]
    pts = list(video.pts)
    pts[expected[1]] += 1
    with pytest.raises(ValueError, match=f"PTS кадра {expected[1]}"):
        find_shots(project, replace(video, pts=tuple(pts)), (phrase,))


# @verifies REQ-SEL-001
def test_flash_at_both_window_edges_and_real_double_cut(tmp_path: Path) -> None:
    example = describe(tmp_path)
    project = replace(example.project, radius_seconds=6)
    gray, light, blue = (30, 30, 30), (240, 240, 240), (10, 30, 185)
    colors = [gray] * 75 + [light] + [gray] * 24 + [light] + [blue] * 49
    ffmpeg(
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "64x36",
        "-framerate",
        "25",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "25",
        str(project.film),
        data=b"".join(bytes(color) * 64 * 36 for color in colors),
    )
    video = admit_video(project.film)
    phrase = replace(example.phrases[0], anchor_ms=3000)
    full = find_shots(project, video, (phrase,))
    assert full.regions[0].cuts == (100, 101)
    assert full.candidates["001"][0].available == Frames(0, 100)
    for frame in (75, 76, 100, 101):
        single = find_shots(
            replace(project, radius_seconds=0.02),
            video,
            (replace(phrase, anchor_ms=frame * 40 + 20),),
        )
        (region,) = single.regions
        assert region.frames == Frames(frame, frame + 1)
        assert region.cuts == tuple(i for i in full.regions[0].cuts if i == frame)
        (candidate,) = single.candidates["001"]
        assert candidate.available == region.frames
        (image,) = candidate.images
        assert image.frame == frame
        if frame == 75:
            data = ffmpeg(
                "-i",
                "pipe:0",
                "-f",
                "rawvideo",
                "pipe:1",
                data=single.png[image.image_id],
            )
            assert min(data) > 230


def test_short_action_at_end_of_one_shot(tmp_path: Path) -> None:
    example = describe(tmp_path)
    project = replace(
        example.project,
        radius_seconds=10,
        analysis=replace(example.project.analysis, images_per_shot=4),
    )
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=black:s=64x36:r=25:d=10",
        "-vf",
        "drawbox=x=0:y=0:w=12:h=12:color=white:t=fill:enable='gte(n,248)'",
        "-c:v",
        "libx264",
        str(project.film),
    )
    result = find_shots(project, admit_video(project.film), example.phrases[:1])
    (shot,) = result.candidates["001"]
    assert shot.available == Frames(0, 250)
    assert [i.frame for i in shot.images] == [0, 60, 166, 249]
    rgb = ffmpeg(
        "-i",
        "pipe:0",
        "-f",
        "rawvideo",
        "pipe:1",
        data=result.png[shot.images[-1].image_id],
    )
    assert min(rgb[:3]) > 240 and max(rgb[-3:]) < 10


def test_invalid_input_and_failed_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    example = generate(tmp_path)
    project, phrases = example.project, example.phrases
    video = admit_video(project.film)
    invalid = replace(project.analysis, sampling="other")
    with pytest.raises(ValueError, match="sampling"):
        find_shots(replace(project, analysis=invalid), video, phrases)
    with pytest.raises(ValueError, match="radius"):
        find_shots(replace(project, radius_seconds=0), video, phrases)
    with pytest.raises(ValueError, match="ориентир"):
        find_shots(project, video, (replace(phrases[0], anchor_ms=5000),))
    with pytest.raises(ValueError, match="ID"):
        find_shots(project, video, phrases * 2)
    monkeypatch.setenv("RECAP_FFMPEG", sys.executable)
    with pytest.raises(ValueError, match="Ошибка FFmpeg"):
        find_shots(project, video, phrases)
    project.film.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Фильм"):
        find_shots(project, video, phrases)
