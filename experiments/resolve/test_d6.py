"""Проверки материалов D6 до импорта, не поведения Resolve."""

import json
import shutil
import subprocess
import wave
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path
from struct import iter_unpack

import pytest

from . import d6, s01


def test_new_folder_only(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        d6.prepare(tmp_path)
    assert not list(tmp_path.iterdir())
    (tmp_path / ".git").mkdir()
    with pytest.raises(ValueError, match="вне Git"):
        d6.prepare(tmp_path / "example")


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("Нужен FFmpeg")
    path = tmp_path_factory.mktemp("d6") / "Проба #1"
    d6.prepare(path)
    return path


def extract(movie: Path, stream: str, *args: str) -> bytes:
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(movie), "-map", stream, *args, "pipe:1"]
    )


def test_movies(folder: Path) -> None:
    sound, silent = folder / "sound.mkv", folder / "silent.mkv"
    video, main, second = json.loads(s01.probe(sound))["streams"]
    assert video["codec_name"] == "h264" and video["avg_frame_rate"] == "25/1"
    for default, stream in ((1, main), (0, second)):
        assert stream["codec_name"] == "pcm_s16le"
        assert stream["channels"] == 1 and stream["sample_rate"] == "48000"
        assert stream["disposition"]["default"] == default
        assert stream["start_time"] == video["start_time"] == "0.000000"
    assert len(json.loads(s01.probe(silent))["streams"]) == 1
    copy = ("-c", "copy", "-f", "h264")
    assert extract(sound, "0:v", *copy) == extract(silent, "0:v", *copy)
    frames = extract(
        sound,
        "0:v",
        "-vf",
        "scale=160:90:flags=neighbor",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
    )
    assert frames.translate(b"\0" * 128 + b"\xff" * 128) == b"".join(
        s01.numbered_frame(i) for i in range(250)
    )


def tones(pcm: bytes) -> list[int]:
    # Число переходов через ноль вверх за каждую секунду.
    assert len(pcm) == 10 * 96000
    result = []
    for start in range(0, len(pcm), 96000):
        samples = [v for (v,) in iter_unpack("<h", pcm[start : start + 96000])]
        result.append(sum(a <= 0 < b for a, b in pairwise(samples)))
    return result


def test_selected_audio(folder: Path) -> None:
    movie = folder / "sound.mkv"
    assert tones(extract(movie, "0:a:0", "-f", "s16le")) == [440] * 10
    with wave.open(str(folder / "second.wav")) as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 48000
        pcm = wav.readframes(wav.getnframes())
    assert pcm == extract(movie, "0:a:1", "-f", "s16le")
    assert tones(pcm) == [660] * 5 + [880] * 5


@pytest.mark.parametrize("name", ["sound", "silent"])
def test_timeline(folder: Path, name: str) -> None:
    xml = ET.parse(folder / f"{name}.xml")
    assert xml.getroot().get("version") == "5"
    assert xml.findtext("sequence/duration") == "125"
    assert xml.findtext("sequence/rate/timebase") == "25"
    assert xml.findtext("sequence/rate/ntsc") == "FALSE"
    assert xml.findtext("sequence/timecode/string") == "01:00:00:00"
    assert xml.findtext("sequence/timecode/displayformat") == "NDF"
    sources = {"video": folder / f"{name}.mkv"}
    if name == "sound":
        sources["audio"] = folder / "second.wav"
    else:
        assert xml.find(".//audio") is None
    for kind, path in sources.items():
        (lane,) = xml.findall(f"sequence/media/{kind}/track")
        first, second = lane.findall("clipitem")
        assert first.findtext("file/pathurl") == path.as_uri()
        assert first.findtext("file/duration") == "250"
        source, reference = lane.findall("clipitem/file")
        assert reference.attrib == {"id": source.attrib["id"]}
        assert len(reference) == 0
        for item, bounds in ((first, (0, 50, 150, 200)), (second, (50, 100, 25, 75))):
            assert item.findtext("sourcetrack/mediatype") == kind
            assert item.findtext("sourcetrack/trackindex") == "1"
            keys = ("start", "end", "in", "out")
            assert tuple(item.findtext(k) for k in keys) == tuple(map(str, bounds))


def test_captions(folder: Path) -> None:
    cues = (folder / "captions.srt").read_text(encoding="utf-8").strip().split("\n\n")
    assert cues == [
        "1\n00:00:00,000 --> 00:00:01,000\nПривет, мир!",
        "2\n00:00:01,000 --> 00:00:03,000\nСтрока один\nСтрока два",
        "3\n00:00:03,000 --> 00:00:04,000\nЁж и ёлка",
        "4\n00:00:04,000 --> 00:00:05,000\nКонец — без видео",
    ]
