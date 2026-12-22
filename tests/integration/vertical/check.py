"""Проверка файлов из окна T27 перед ручным импортом M1."""

import argparse
import hashlib
import json
import wave
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

from experiments.resolve.s01 import timecode
from tests.fixtures.vertical import CLIPS, FPS, GAP, RATE, VOICE

LENGTH = CLIPS[-1].timeline.end
SAMPLES = VOICE[-1].end_sample


def expect(label: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise ValueError(f"{label}: ожидалось {expected!r}, получено {actual!r}")


def fields(node: ET.Element, **values: str | int) -> None:
    for key, value in values.items():
        expect(f"{node.tag}/{key}", [e.text for e in node.findall(key)], [str(value)])


def check_xml(xml: Path, film: Path, wav: Path) -> None:
    # @verifies REQ-OUT-001
    root = ET.parse(xml).getroot()
    expect("формат", (root.tag, root.get("version")), ("xmeml", "5"))
    (seq,) = root.findall("sequence")
    fields(seq, name=xml.parent.name, duration=LENGTH)
    (tc,) = seq.findall("timecode")
    fields(tc, string="01:00:00:00", frame=90000, displayformat="NDF")
    for parent in (seq, tc, *seq.iter("clipitem")):
        expect(f"{parent.tag}/rate", len(parent.findall("rate")), 1)
    for rate in seq.iter("rate"):
        fields(rate, timebase=25, ntsc="FALSE")

    # @verifies REQ-OUT-002
    (video,) = seq.findall("media/video/track")
    expect("V1", [c.tag for c in video], ["clipitem"] * len(CLIPS))
    for item, clip in zip(video, CLIPS, strict=True):
        expect("V1 ID", item.get("id"), clip.clip_id)
        fields(
            item,
            name=film.name,
            duration=125,
            start=clip.timeline.start,
            end=clip.timeline.end,
            out=clip.source.end,
            **{"in": clip.source.start},
        )
        (source,) = item.findall("sourcetrack")
        fields(source, mediatype="video", trackindex=1)
        (media,) = item.findall("file")
        expect("V1 file", media.get("id"), "film")
        if clip == CLIPS[0]:
            fields(media, pathurl=film.as_uri(), duration=125)
        else:
            expect("повторная ссылка на film", len(media), 0)

    # @verifies REQ-OUT-003
    (audio,) = seq.findall("media/audio/track")
    expect("A1", [c.tag for c in audio], ["clipitem"])
    voice = audio[0]
    fields(
        voice,
        name=wav.name,
        duration=LENGTH,
        start=0,
        end=LENGTH,
        out=LENGTH,
        **{"in": 0},
    )
    (source,) = voice.findall("sourcetrack")
    fields(source, mediatype="audio", trackindex=1)
    (media,) = voice.findall("file")
    expect("A1 file", media.get("id"), "voice")
    fields(media, pathurl=wav.as_uri(), duration=LENGTH)
    (info,) = media.findall("media/audio")
    fields(info, channelcount=1)
    (format_info,) = info.findall("samplecharacteristics")
    fields(format_info, depth=16, samplerate=RATE)


def pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as track:
        expect(path.name, track.getparams()[:4], (1, 2, RATE, SAMPLES))
        data = track.readframes(SAMPLES)
        expect(f"{path.name} байт PCM", len(data), SAMPLES * 2)
        return data


def check_report(xml: Path, wav: Path) -> None:
    report = json.loads(xml.with_name("report.json").read_text("utf-8"))
    expect("build_id", report["build_id"], xml.parent.name)
    expect("timeline_file", report["timeline_file"], str(xml))
    expect("narration_file", report["narration_file"], str(wav))
    expect("fps", report["fps"], {"numerator": 25, "denominator": 1})
    expect("drop_frame", report["drop_frame"] is False, True)
    expect("start_timecode", report["start_timecode"], "01:00:00:00")
    expect("duration_samples", report["duration_samples"], SAMPLES)
    expect("sample_rate_hz", report["sample_rate_hz"], RATE)
    for row, clip in zip(report["clips"], CLIPS, strict=True):
        expect("clip_id", row["clip_id"], clip.clip_id)
        expect("source", row["source"], asdict(clip.source))
        expect("timeline", row["timeline"], asdict(clip.timeline))

    # @verifies REQ-OUT-004
    # @verifies REQ-HIST-003
    gap = GAP.timeline
    expect("gap_frames", report["gap_frames"], gap.end - gap.start)
    (issue,) = report["issues"]
    for key, value in asdict(GAP).items():
        expect(f"пробел: {key}", issue[key], value)
    expect("начало пробела", issue["start_timecode"], timecode(gap.start, int(FPS)))
    expect("конец пробела", issue["end_timecode"], timecode(gap.end, int(FPS)))


def reject_link(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError(f"Недопустимая ссылка: {path}")


def check(xml: Path) -> None:
    root = Path.home() / "RecapStudio-Test-T27"
    reject_link(root)
    root = root.resolve(strict=True)
    expected = root / "exports" / xml.parent.name / "timeline.xml"
    expect("путь T27", xml, expected)
    film = root / "film.mkv"
    marker = root / ".t27-film.sha256"
    wav = xml.with_name("narration.wav")
    reference = root / "reference.wav"
    for path in (
        film,
        marker,
        reference,
        xml.parent.parent,
        xml.parent,
        xml,
        wav,
        xml.with_name("report.json"),
    ):
        reject_link(path)
    with film.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    expect("film.mkv SHA-256", digest, marker.read_text("ascii"))
    check_xml(xml, film, wav)
    if wav.samefile(reference) or pcm(wav) != pcm(reference):
        raise ValueError("A1: нужен отдельный WAV с PCM эталона T01")
    check_report(xml, wav)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    xml = parser.parse_args().xml
    try:
        check(xml)
    except (
        OSError,
        EOFError,
        ValueError,
        TypeError,
        KeyError,
        ET.ParseError,
        wave.Error,
    ) as exc:
        parser.exit(1, f"M1: {xml}: {exc or type(exc).__name__}\n")
    print(f"Файлы T27 соответствуют T01: {xml}")
    print("25 NDF, V1: 3 клипа, пробел 003 [01:00:02:16, 01:00:03:01).")
    print(f"A1: {SAMPLES} отсчёта PCM. Импорт в Resolve не проверен.")
