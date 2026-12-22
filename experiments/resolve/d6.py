"""Опыт D6: создать два варианта монтажа и общий SRT для проверки в Resolve."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

from .s01 import SAMPLE_RATE, ffmpeg, fields, numbered_frame

CAPTIONS = """1
00:00:00,000 --> 00:00:01,000
Привет, мир!

2
00:00:01,000 --> 00:00:03,000
Строка один
Строка два

3
00:00:03,000 --> 00:00:04,000
Ёж и ёлка

4
00:00:04,000 --> 00:00:05,000
Конец — без видео
"""


def rate(parent: ET.Element) -> None:
    fields(ET.SubElement(parent, "rate"), timebase=25, ntsc="FALSE")


def picture(parent: ET.Element) -> None:
    info = ET.SubElement(parent, "samplecharacteristics")
    rate(info)
    fields(info, width=1280, height=720)


def track(media: ET.Element, kind: str, path: Path) -> None:
    stream = ET.SubElement(media, kind)
    if kind == "video":
        picture(ET.SubElement(stream, "format"))
    lane = ET.SubElement(stream, "track")
    for start, first in ((0, 150), (50, 25)):
        item = ET.SubElement(lane, "clipitem", id=f"{kind}-{start}")
        fields(item, name=path.name, duration=250)
        rate(item)
        fields(item, start=start, end=start + 50, **{"in": first}, out=first + 50)
        file = ET.SubElement(item, "file", id=f"{kind}-source")
        fields(ET.SubElement(item, "sourcetrack"), mediatype=kind, trackindex=1)
        if start == 0:
            fields(file, name=path.name, pathurl=path.as_uri())
            rate(file)
            fields(file, duration=250)
            source = ET.SubElement(ET.SubElement(file, "media"), kind)
            if kind == "video":
                picture(source)
            else:
                info = ET.SubElement(source, "samplecharacteristics")
                fields(info, depth=16, samplerate=SAMPLE_RATE)
                fields(source, channelcount=1)


def timeline(movie: Path, wav: Path | None) -> None:
    root = ET.Element("xmeml", version="5")
    sequence = ET.SubElement(root, "sequence", id="sequence-1")
    fields(sequence, name=movie.stem, duration=125)
    rate(sequence)
    tc = ET.SubElement(sequence, "timecode")
    rate(tc)
    fields(tc, string="01:00:00:00", frame=90000, displayformat="NDF")
    media = ET.SubElement(sequence, "media")
    track(media, "video", movie)
    if wav is not None:
        track(media, "audio", wav)
    ET.indent(root)
    movie.with_suffix(".xml").write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n'
        + ET.tostring(root, encoding="utf-8")
    )


def prepare(folder: Path) -> None:
    folder = folder.resolve()
    if any((p / ".git").exists() for p in folder.parents):
        raise ValueError("Нужна новая папка вне Git")
    folder.mkdir()
    sound = folder / "sound.mkv"
    silent = folder / "silent.mkv"
    wav = folder / "second.wav"
    ffmpeg(
        "-f",
        "rawvideo",
        "-pixel_format",
        "gray",
        "-video_size",
        "160x90",
        "-framerate",
        "25",
        "-i",
        "pipe:0",
        "-f",
        "lavfi",
        "-i",
        "sine=440:sample_rate=48000:duration=10",
        "-f",
        "lavfi",
        "-i",
        "sine=660:sample_rate=48000:duration=5[a];"
        "sine=880:sample_rate=48000:duration=5[b];[a][b]concat=n=2:v=0:a=1",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:a",
        "-vf",
        "scale=1280:720:flags=neighbor",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-c:a",
        "pcm_s16le",
        "-disposition:a:0",
        "default",
        "-disposition:a:1",
        "0",
        str(sound),
        data=b"".join(numbered_frame(i) for i in range(250)),
    )
    ffmpeg("-i", str(sound), "-map", "0:v:0", "-c", "copy", str(silent))
    ffmpeg("-i", str(sound), "-map", "0:a:1", "-c", "copy", str(wav))
    timeline(sound, wav)
    timeline(silent, None)
    (folder / "captions.srt").write_text(CAPTIONS, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    prepare(args.folder)
    print(args.folder.resolve())
