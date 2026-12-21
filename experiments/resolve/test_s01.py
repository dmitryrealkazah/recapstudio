"""Контроль артефактов эксперимента, не тест импорта в Resolve."""

import json
import shutil
import subprocess
import wave
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from urllib.parse import unquote

import pytest

from . import s01


def test_refuse_overwrite_and_repo(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        s01.prepare(tmp_path)
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError, match="вне Git"):
        s01.prepare(tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_ndf() -> None:
    assert s01.timecode(36, 24) == "01:00:01:12"
    assert s01.timecode(36, 25) == "01:00:01:11"
    assert s01.timecode(36, 30) == "01:00:01:06"
    assert s01.timecode(77441, 24, start_hour=0) == "00:53:46:17"
    assert s01.timecode(154881, 24, start_hour=0) == "01:47:33:09"


def test_integer_rate_and_escaped_paths(tmp_path: Path) -> None:
    movie = tmp_path / "Эпизод #1 & 2.mkv"
    wav = tmp_path / "Диктор 100%.wav"
    tree = s01.timeline(movie, wav, Fraction(25), 500, 1920, 1080)
    root = ET.fromstring(ET.tostring(tree))
    assert root.findtext("sequence/timecode/frame") == "90000"
    assert root.findtext("sequence/rate/timebase") == "25"
    assert root.findtext("sequence/rate/ntsc") == "FALSE"
    assert root.findtext(".//video/track/clipitem/file/duration") == "500"
    urls = [e.text or "" for e in root.iter("pathurl")]
    assert len(urls) == 2
    for path, url in zip((movie, wav), urls, strict=True):
        assert url.startswith("file:///") and url.isascii()
        assert " " not in url and "#" not in url
        assert unquote(url).endswith("/" + path.name)


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Нужен FFmpeg"
)
def test_generated_package(tmp_path: Path) -> None:
    folder = tmp_path / "Путь с пробелами #1"
    s01.prepare(folder)
    movie = folder / "Кадры фильма.mkv"
    wav = folder / "Пробный диктор.wav"
    streams = json.loads((folder / "source.json").read_bytes())["streams"]
    assert [s["codec_type"] for s in streams] == ["video", "audio"]
    assert streams[0]["avg_frame_rate"] == "24000/1001"
    assert len({p.read_bytes() for p in folder.glob("check-*.png")}) == 5
    with wave.open(str(wav)) as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (
            48000,
            1,
            2,
        )
        assert audio.getnframes() == 240240
        for _ in range(120):
            assert any(audio.readframes(2002))

    root = ET.parse(folder / "S01.xml").getroot()
    assert (root.tag, root.get("version")) == ("xmeml", "5")
    assert root.findtext("sequence/duration") == "120"
    assert root.findtext("sequence/timecode/frame") == "86400"
    assert root.findtext("sequence/timecode/string") == "01:00:00:00"
    assert root.findtext("sequence/timecode/displayformat") == "NDF"
    for rate in root.iter("rate"):
        assert (rate.findtext("timebase"), rate.findtext("ntsc")) == ("24", "TRUE")

    tracks = root.findall("sequence/media/*/track")
    assert len(tracks) == 2
    video, audio_track = tracks
    late, early = video.findall("clipitem")
    (tone,) = audio_track.findall("clipitem")
    for item, bounds, kind in (
        (late, (0, 36, 144, 180), "video"),
        (early, (60, 120, 24, 84), "video"),
        (tone, (0, 120, 0, 120), "audio"),
    ):
        assert (
            tuple(int(item.findtext(k, "")) for k in ("start", "end", "in", "out"))
            == bounds
        )
        assert item.findtext("sourcetrack/mediatype") == kind
    assert late.findtext("file/duration") == "240"
    assert late.findtext("file/pathurl") == movie.as_uri()
    assert late.find("file[@id='film']") is not None
    assert early.find("file[@id='film']") is not None
    assert tone.findtext("file/pathurl") == wav.as_uri()
    for link in root.iter("pathurl"):
        assert Path.from_uri(link.text or "").is_file()

    before = movie.read_bytes()
    second = tmp_path / "Вторая версия"
    s01.prepare(second, movie)
    assert movie.read_bytes() == before
    other = ET.parse(second / "S01.xml")
    assert other.findtext(".//video/track/clipitem/file/pathurl") == movie.as_uri()
    assert (
        other.findtext(".//audio/track/clipitem/file/pathurl")
        == (second / wav.name).as_uri()
    )
    assert wav.exists()

    with pytest.raises(ValueError, match="видеопотока"):
        s01.prepare(tmp_path / "no-video", wav)
    short = tmp_path / "short.mkv"
    s01.ffmpeg("-i", str(movie), "-t", "1", "-c", "copy", str(short))
    with pytest.raises(ValueError, match="запас"):
        s01.prepare(tmp_path / "short", short)


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Нужен FFmpeg"
)
def test_explicit_2997_125_mapping(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def generate(movie: Path, gap: int) -> None:
        s01.ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=2997/125:duration=10",
            "-f",
            "lavfi",
            "-i",
            "sine=duration=12",
            "-vf",
            rf"setpts=PTS+{gap}*gte(N\,180)",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-c:a",
            "pcm_s16le",
            str(movie),
        )

    movie = tmp_path / "Длинное аудио.mkv"
    generate(movie, 0)
    before = movie.read_bytes()
    with pytest.raises(ValueError, match="--map-2997-125"):
        s01.prepare(tmp_path / "implicit", movie)
    folder = tmp_path / "explicit"
    s01.prepare(folder, movie, map_2997_125=True)
    assert movie.read_bytes() == before
    assert (
        "source=2997/125 frames=240 timeline=24000/1001 NDF samples=240240"
        in capsys.readouterr().out
    )
    metadata = json.loads((folder / "source.json").read_bytes())
    assert float(metadata["format"]["duration"]) >= 12
    root = ET.parse(folder / "S01.xml")
    assert root.findtext(".//video/track/clipitem/file/pathurl") == movie.as_uri()
    assert root.findtext(".//video/track/clipitem/file/duration") == "240"
    assert root.findtext("sequence/timecode/displayformat") == "NDF"
    for rate in root.iter("rate"):
        assert (rate.findtext("timebase"), rate.findtext("ntsc")) == ("24", "TRUE")
    with wave.open(str(folder / "Пробный диктор.wav")) as audio:
        assert (audio.getframerate(), audio.getnframes()) == (48000, 240240)

    broken = tmp_path / "Пропуск.mkv"
    generate(broken, 1)
    with pytest.raises(ValueError, match="вне сетки"):
        s01.prepare(tmp_path / "broken", broken, map_2997_125=True)
    assert not (tmp_path / "broken/S01.xml").exists()
    with pytest.raises(ValueError, match="вне сетки"):
        s01.prepare(
            tmp_path / "far-broken", broken, map_2997_125=True, far_starts=(60, 120)
        )


def test_far_limits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--source"):
        s01.prepare(tmp_path / "bad", map_2997_125=True, far_starts=(60, 180))
    with pytest.raises(ValueError, match="--map-2997-125"):
        s01.prepare(tmp_path / "bad", tmp_path / "input.mkv", far_starts=(60, 180))
    pts = list(range(240))
    tick = Fraction(125, 2997)
    for starts in ((-1, 180), (150, 180), (60, 181)):
        with pytest.raises(ValueError, match="в пределах видео"):
            s01.far_checks(starts, pts, tick)
    frames, report = s01.far_checks((0, 180), pts, tick)
    assert frames == [0, 1, 34, 35, 36, 179, 180, 181, 238, 239]
    assert "frame-239.png source_NDF=00:00:09:23 PTS=239" in report


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Нужен FFmpeg"
)
def test_far_frames_and_neighbors(tmp_path: Path) -> None:
    movie = tmp_path / "Номера 2997.mkv"
    s01.ffmpeg(
        "-f",
        "rawvideo",
        "-pixel_format",
        "gray",
        "-video_size",
        "160x90",
        "-framerate",
        "2997/125",
        "-i",
        "pipe:0",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        str(movie),
        data=b"".join(s01.numbered_frame(i) for i in range(480)),
    )
    folder = tmp_path / "Дальние кадры"
    s01.prepare(folder, movie, map_2997_125=True, far_starts=(240, 419))
    root = ET.parse(folder / "S01.xml")
    items = root.findall(".//video/track/clipitem")
    assert [
        tuple(int(item.findtext(k, "")) for k in ("start", "end", "in", "out"))
        for item in items
    ] == [(0, 36, 240, 276), (60, 120, 419, 479)]
    assert items[0].findtext("file/duration") == "480"
    assert items[0].findtext("file/pathurl") == movie.as_uri()
    assert root.findtext(".//audio/track/clipitem/end") == "120"
    with wave.open(str(folder / "Пробный диктор.wav")) as audio:
        assert audio.getnframes() == 240240
    report = (folder / "checks.txt").read_text(encoding="utf-8")
    assert "V1=35 01:00:01:11 -> frame-275.png" in report
    assert "V1=36 01:00:01:12 -> gap" in report
    assert "V1=59 01:00:02:11 -> gap" in report
    assert "V1=60 01:00:02:12 -> frame-419.png" in report
    assert "frame-478.png source_NDF=00:00:19:22" in report
    numbers = [239, 240, 241, 274, 275, 276, 418, 419, 420, 477, 478, 479]
    paths = [folder / f"frame-{n}.png" for n in numbers]
    assert set(paths) == set(folder.glob("*.png"))
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-i",
            "pipe:0",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        input=b"".join(p.read_bytes() for p in paths),
    )
    assert bytes(255 if v > 128 else 0 for v in raw) == b"".join(
        s01.numbered_frame(n) for n in numbers
    )
