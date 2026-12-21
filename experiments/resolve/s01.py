"""Опыт S01: подготовить медиа и кандидата FCP 7 XML, не запускать Resolve."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

FPS = Fraction(24000, 1001)
EXPERIMENTAL_RATE = Fraction(2997, 125)
LENGTH = 120
BASE_STARTS = (144, 24)
SAMPLE_RATE = 48000
DIGITS = (
    "111101101101111",
    "010110010010111",
    "111001111100111",
    "111001111001111",
    "101101111001001",
    "111100111001111",
    "111100111101111",
    "111001001001001",
    "111101111101111",
    "111101111001111",
)


def numbered_frame(index: int) -> bytes:
    pixels = bytearray(160 * 90)
    for column, digit in enumerate(f"{index:03}"):
        for i, bit in enumerate(DIGITS[int(digit)]):
            if bit == "1":
                x = 25 + column * 40 + i % 3 * 10
                y = 20 + i // 3 * 10
                for row in range(y, y + 10):
                    start = row * 160 + x
                    pixels[start : start + 10] = b"\xff" * 10
    return bytes(pixels)


def ffmpeg(*args: str, data: bytes = b"", cwd: Path | None = None) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-n", *args], input=data, cwd=cwd, check=True
    )


def synthetic(path: Path) -> None:
    ffmpeg(
        "-f",
        "rawvideo",
        "-pixel_format",
        "gray",
        "-video_size",
        "160x90",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:sample_rate=48000:duration=10.01",
        "-vf",
        "scale=1280:720:flags=neighbor",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-c:a",
        "pcm_s16le",
        str(path),
        data=b"".join(numbered_frame(i) for i in range(240)),
    )


def probe(path: Path) -> bytes:
    return subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ]
    )


def timecode(offset: int, base: int, *, start_hour: int = 1) -> str:
    seconds, frames = divmod(offset, base)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours + start_hour:02}:{minutes:02}:{seconds:02}:{frames:02}"


def fields(parent: ET.Element, **values: str | int) -> None:
    for key, value in values.items():
        ET.SubElement(parent, key).text = str(value)


def timeline(
    source: Path,
    wav: Path,
    fps: Fraction,
    duration: int,
    width: int,
    height: int,
    starts: tuple[int, int] = BASE_STARTS,
) -> ET.Element:
    base = round(fps)

    def rate(parent: ET.Element) -> None:
        fields(
            ET.SubElement(parent, "rate"), timebase=base, ntsc=str(base != fps).upper()
        )

    def picture(parent: ET.Element) -> None:
        info = ET.SubElement(parent, "samplecharacteristics")
        rate(info)
        fields(info, width=width, height=height)

    root = ET.Element("xmeml", version="5")
    sequence = ET.SubElement(root, "sequence", id="sequence-1")
    fields(sequence, name=wav.parent.name, duration=LENGTH)
    rate(sequence)
    tc = ET.SubElement(sequence, "timecode")
    rate(tc)
    fields(tc, string=timecode(0, base), frame=3600 * base, displayformat="NDF")
    media = ET.SubElement(sequence, "media")
    video = ET.SubElement(media, "video")
    picture(ET.SubElement(video, "format"))
    v1 = ET.SubElement(video, "track")
    a1 = ET.SubElement(ET.SubElement(media, "audio"), "track")

    def clip(
        track: ET.Element, name: str, start: int, end: int, first: int
    ) -> ET.Element:
        is_video = track is v1
        path = source if is_video else wav
        size = duration if is_video else LENGTH
        item = ET.SubElement(track, "clipitem", id=name)
        fields(item, name=path.name, duration=size)
        rate(item)
        fields(item, start=start, end=end, **{"in": first}, out=first + end - start)
        file = ET.SubElement(item, "file", id="film" if is_video else "voice")
        fields(
            ET.SubElement(item, "sourcetrack"),
            mediatype="video" if is_video else "audio",
            trackindex=1,
        )
        return file

    film = clip(v1, "late", 0, 36, starts[0])
    clip(v1, "early", 60, LENGTH, starts[1])
    fields(film, name=source.name, pathurl=source.as_uri())
    rate(film)
    fields(film, duration=duration)
    picture(ET.SubElement(ET.SubElement(film, "media"), "video"))
    voice = clip(a1, "tone", 0, LENGTH, 0)
    fields(voice, name=wav.name, pathurl=wav.as_uri())
    rate(voice)
    fields(voice, duration=LENGTH)
    audio = ET.SubElement(ET.SubElement(voice, "media"), "audio")
    fields(
        ET.SubElement(audio, "samplecharacteristics"), depth=16, samplerate=SAMPLE_RATE
    )
    fields(audio, channelcount=1)
    return root


def packet_pts_on_grid(source: Path, tick: Fraction) -> list[int]:
    packets = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_packets",
                "-show_entries",
                "packet=pts",
                "-of",
                "json",
                str(source),
            ]
        )
    )["packets"]
    if not packets or any(not isinstance(p.get("pts"), int) for p in packets):
        raise ValueError("Нет PTS для всех видеопакетов")
    # B-кадры приходят не в порядке показа. Сравниваем с общей сеткой, не с соседом.
    pts = sorted(p["pts"] for p in packets)
    if tick <= 0 or tick * EXPERIMENTAL_RATE >= 1:
        raise ValueError("Неподходящий time_base")
    step = 1 / (tick * EXPERIMENTAL_RATE)
    for index, value in enumerate(pts):
        if abs(value - pts[0] - index * step) > Fraction(1, 2):
            raise ValueError(f"PTS вне сетки 2997/125: кадр {index}, PTS {value}")
    return pts


def far_checks(
    starts: tuple[int, int], pts: list[int], tick: Fraction
) -> tuple[list[int], str]:
    middle, last = starts
    if middle < 0 or middle + 36 > last or last + 60 > len(pts):
        raise ValueError("Нужны два непересекающихся клипа по порядку в пределах видео")
    boundaries = {0: middle, 35: middle + 35, 60: last, 119: last + 59}
    frames = sorted(
        {
            frame + delta
            for frame in boundaries.values()
            for delta in (-1, 0, 1)
            if 0 <= frame + delta < len(pts)
        }
    )
    lines = [
        f"frames={len(pts)} time_base={tick} source={EXPERIMENTAL_RATE} timeline={FPS} NDF"
    ]
    for offset in (0, 35, 36, 59, 60, 119):
        frame = boundaries.get(offset)
        target = "gap" if frame is None else f"frame-{frame}.png"
        lines.append(f"V1={offset} {timecode(offset, 24)} -> {target}")
    for frame in frames:
        tc = timecode(frame, 24, start_hour=0)
        lines.append(f"frame-{frame}.png source_NDF={tc} PTS={pts[frame]}")
    return frames, "\n".join(lines) + "\n"


def prepare(
    folder: Path,
    source: Path | None = None,
    *,
    map_2997_125: bool = False,
    far_starts: tuple[int, int] | None = None,
) -> None:
    if far_starts is not None and (source is None or not map_2997_125):
        raise ValueError("--far-starts требует --source и --map-2997-125")
    folder = folder.resolve()
    if any((p / ".git").exists() for p in folder.parents):
        raise ValueError("Нужна новая папка вне Git")
    if source is not None:
        source = source.resolve(strict=True)
    folder.mkdir()
    if source is None:
        source = folder / "Кадры фильма.mkv"
        synthetic(source)
    metadata = probe(source)
    (folder / "source.json").write_bytes(metadata)
    info = json.loads(metadata)
    videos = [s for s in info["streams"] if s["codec_type"] == "video"]
    if not videos or videos[0]["disposition"]["attached_pic"]:
        raise ValueError("Нет первого видеопотока для опыта")
    video = videos[0]
    if video["avg_frame_rate"] == "0/0":
        raise ValueError("Неизвестная частота видео")
    source_fps = Fraction(video["avg_frame_rate"])
    frames = [24, 83, 144, 179, 180]
    report = ""
    if map_2997_125:
        if (
            video["codec_name"] != "h264"
            or source_fps != EXPERIMENTAL_RATE
            or Fraction(video["r_frame_rate"]) != EXPERIMENTAL_RATE
        ):
            raise ValueError("--map-2997-125 требует H.264 с обеими частотами 2997/125")
        tick = Fraction(video["time_base"])
        pts = packet_pts_on_grid(source, tick)
        duration = len(pts)
        if far_starts is not None:
            frames, report = far_checks(far_starts, pts, tick)
        fps = FPS
    else:
        if source_fps == EXPERIMENTAL_RATE:
            raise ValueError("Для пробы 2997/125 → 24000/1001 нужен --map-2997-125")
        if source_fps not in (24, 25, 30, FPS, Fraction(30000, 1001)):
            raise ValueError(f"Частота вне опыта: {source_fps}")
        fps = source_fps
        duration = round(
            Fraction(video.get("duration") or info["format"]["duration"]) * fps
        )
    if far_starts is None and duration <= 180:
        raise ValueError("Нужен запас после кадра 179")
    # n отсчитывается с начала декодирования в порядке показа, без перемотки и fps.
    ffmpeg(
        "-xerror",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-vf",
        "select=" + "+".join(rf"eq(n\,{n})" for n in frames),
        "-frames:v",
        str(len(frames)),
        "-fps_mode",
        "passthrough",
        "check-%d.png",
        cwd=folder,
    )
    for index, frame in enumerate(frames, start=1):
        png = folder / f"check-{index}.png"
        if not png.is_file():
            raise ValueError("Не удалось прочитать все контрольные кадры")
        if far_starts is not None:
            png.rename(folder / f"frame-{frame}.png")
    if report:
        (folder / "checks.txt").write_text(report, encoding="utf-8")
    wav = folder / "Пробный диктор.wav"
    samples = int(SAMPLE_RATE * LENGTH / fps)
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000",
        "-af",
        f"atrim=end_sample={samples}",
        "-c:a",
        "pcm_s16le",
        str(wav),
    )
    root = timeline(
        source,
        wav,
        fps,
        duration,
        video["width"],
        video["height"],
        far_starts or BASE_STARTS,
    )
    ET.indent(root)
    xml = folder / "S01.xml"
    xml.write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n'
        + ET.tostring(root, encoding="utf-8")
    )
    print(xml)
    print(f"source={source_fps} frames={duration} timeline={fps} NDF samples={samples}")
    if report:
        print(report, end="")
    else:
        for offset in (0, 35, 36, 59, 60, 119, 120):
            print(offset, timecode(offset, round(fps)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--map-2997-125",
        action="store_true",
        help="только опыт: представить H.264 2997/125 в XML как 24000/1001 NDF",
    )
    parser.add_argument(
        "--far-starts",
        type=int,
        nargs=2,
        metavar=("MIDDLE", "END"),
        help="начальные кадры двух дальних клипов (от нуля), только с --source и --map-2997-125",
    )
    args = parser.parse_args()
    prepare(
        args.folder,
        args.source,
        map_2997_125=args.map_2997_125,
        far_starts=tuple(args.far_starts) if args.far_starts else None,
    )
