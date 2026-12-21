"""Final Cut Pro 7 XML для частот D3."""

import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

from backend.contracts import EditPlan, Frames


def timebase(fps: Fraction) -> int:
    if fps not in (Fraction(25), Fraction(24000, 1001)):
        raise ValueError(f"Неподдерживаемая частота таймлайна: {fps}")
    return round(fps)


# @requirement REQ-HIST-003
def timecode(frame: int, fps: Fraction) -> str:
    """Кадр V1 от нуля → NDF от 01:00:00:00, без пересчёта в физические секунды."""
    seconds, ff = divmod(frame, timebase(fps))
    hours, seconds = divmod(3600 + seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}:{ff:02}"


def _fields(parent: ET.Element, **fields: str | int) -> None:
    for key, value in fields.items():
        ET.SubElement(parent, key).text = str(value)


# @requirement REQ-OUT-001
def timeline(
    plan: EditPlan,
    narration: Path,
    length: int,
    video_frames: int,
    width: int,
    height: int,
) -> bytes:
    base = timebase(plan.fps)

    def rate(parent: ET.Element) -> None:
        _fields(
            ET.SubElement(parent, "rate"),
            timebase=base,
            ntsc="TRUE" if base == 24 else "FALSE",
        )

    def picture(parent: ET.Element) -> None:
        info = ET.SubElement(parent, "samplecharacteristics")
        rate(info)
        _fields(info, width=width, height=height)

    root = ET.Element("xmeml", version="5")
    sequence = ET.SubElement(root, "sequence", id="sequence-1")
    _fields(sequence, name=narration.parent.name, duration=length)
    rate(sequence)
    tc = ET.SubElement(sequence, "timecode")
    rate(tc)
    _fields(tc, string=timecode(0, plan.fps), frame=3600 * base, displayformat="NDF")
    media = ET.SubElement(sequence, "media")
    video = ET.SubElement(media, "video")
    picture(ET.SubElement(video, "format"))
    v1 = ET.SubElement(video, "track")
    a1 = ET.SubElement(ET.SubElement(media, "audio"), "track")

    def item(track: ET.Element, key: str, src: Frames, dst: Frames) -> ET.Element:
        is_video = track is v1
        path = plan.video.absolute() if is_video else narration
        size = video_frames if is_video else length
        node = ET.SubElement(track, "clipitem", id=key)
        _fields(node, name=path.name, duration=size)
        rate(node)
        _fields(node, start=dst.start, end=dst.end, **{"in": src.start}, out=src.end)
        file = ET.SubElement(node, "file", id="film" if is_video else "voice")
        _fields(
            ET.SubElement(node, "sourcetrack"),
            mediatype="video" if is_video else "audio",
            trackindex=1,
        )
        if not is_video or len(v1) == 1:
            _fields(file, name=path.name, pathurl=path.as_uri())
            rate(file)
            _fields(file, duration=size)
            if is_video:
                picture(ET.SubElement(ET.SubElement(file, "media"), "video"))
        return file

    # @requirement REQ-OUT-002
    # @requirement REQ-EDIT-010
    for clip in plan.clips:
        if clip.source.end > video_frames or clip.timeline.end > length:
            raise ValueError(f"Клип вне границ медиа: {clip.clip_id}")
        item(v1, clip.clip_id, clip.source, clip.timeline)

    # @requirement REQ-OUT-003
    full = Frames(0, length)
    voice = item(a1, "narration", full, full)
    audio = ET.SubElement(ET.SubElement(voice, "media"), "audio")
    _fields(
        ET.SubElement(audio, "samplecharacteristics"),
        depth=16,
        samplerate=plan.voice.sample_rate_hz,
    )
    _fields(audio, channelcount=1)
    ET.indent(root)
    header = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n'
    return (header + ET.tostring(root, encoding="unicode")).encode("utf-8")
