import json
import wave
import xml.etree.ElementTree as ET
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

import pytest

from backend.contracts import Frames, Issue
from backend.edit.assembly import Assembly
from backend.export import _gap_frames, export_build
from backend.export.xmeml import timecode, timeline
from tests.fixtures.vertical import HEIGHT, PHRASE_INTERVALS, RATE, WIDTH, describe


# @verifies REQ-OUT-001
# @verifies REQ-OUT-002
def test_xml_media(tmp_path: Path) -> None:
    plan = describe(tmp_path / "Пример 1").expected
    wav = tmp_path / "build" / "narration.wav"
    xml = ET.fromstring(timeline(plan, wav, 101, 125, WIDTH, HEIGHT))
    assert xml.tag == "xmeml" and xml.get("version") == "5"
    assert xml.findtext("sequence/timecode/string") == "01:00:00:00"
    assert xml.findtext("sequence/timecode/displayformat") == "NDF"
    assert [n.text for n in xml.iter("pathurl")] == [plan.video.as_uri(), wav.as_uri()]
    clips = xml.findall(".//video/track/clipitem")
    assert [c.get("id") for c in clips] == ["c1", "c2", "c3"]
    assert clips[0].findtext("file/duration") == "125"
    assert clips[2].findtext("in") == "15"
    assert clips[2].findtext("file") == ""
    assert clips[2].find("file[@id='film']") is not None
    # @verifies REQ-OUT-003
    (audio,) = xml.findall(".//audio/track/clipitem")
    assert audio.findtext("file/pathurl") == wav.as_uri()
    assert audio.findtext("start") == "0" and audio.findtext("end") == "101"
    assert audio.findtext("file/media/audio/samplecharacteristics/depth") == "16"


# @verifies REQ-OUT-005
# @verifies REQ-OUT-008
def test_truncated_voice_cannot_replace_version(tmp_path: Path) -> None:
    example = describe(tmp_path)
    project = example.project
    project.film.write_bytes(b"source")
    voice = example.expected.voice
    with wave.open(str(voice.wav), "wb") as track:
        track.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        track.writeframes(b"\0\0" * voice.intervals[-1].end_sample)
    original = voice.wav.read_bytes()

    def publish() -> Path:
        return export_build(
            tmp_path,
            project,
            Assembly(example.expected, PHRASE_INTERVALS),
            video_frames=125,
            width=WIDTH,
            height=HEIGHT,
            runtime=None,
            started_ns=perf_counter_ns(),
            stage_ms=(),
            cached_phrases=0,
            qwen_requests=0,
        ).timeline_file.parent

    folder = publish()
    assert voice.wav.read_bytes() == original
    voice.wav.write_bytes(original[:-2])
    with pytest.raises(ValueError, match="Обрезан"):
        publish()
    assert project.film.read_bytes() == b"source"
    assert voice.wav.read_bytes() == original[:-2]
    assert list((tmp_path / "exports").iterdir()) == [folder]
    assert (folder / "narration.wav").read_bytes() == original
    # @verifies REQ-OUT-004
    # @verifies REQ-HIST-005
    project = replace(
        project, radius_seconds=10, analysis=replace(project.analysis, seed=1)
    )
    data = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert data["radius_seconds"] == 2 != project.radius_seconds
    assert data["analysis"]["seed"] == 42 != project.analysis.seed
    (gap,) = data["issues"]
    assert gap["kind"] == "gap" and gap["phrase_id"] == "003"
    assert gap["timeline"] == {"start": 66, "end": 76}
    assert gap["reason"] == "Конфликт за кадры с репликой 004"


# @verifies REQ-HIST-003
def test_ndf_counts_labels_not_elapsed_seconds() -> None:
    assert timecode(150, Fraction(25)) == "01:00:06:00"
    fps = Fraction(24000, 1001)
    assert timecode(86399, fps) == "01:59:59:23"
    assert timecode(86400, fps) == "02:00:00:00"


# @verifies REQ-HIST-004
def test_gap_union() -> None:
    assert (
        _gap_frames(
            (
                Issue("gap", "001", Frames(6, 12), "Нет видео"),
                Issue("identity", "002", Frames(12, 15), "Лицо в тени"),
                Issue("gap", "001", Frames(2, 8), "Конфликт"),
                Issue("gap", "001", Frames(3, 5), "Нет выбора"),
            )
        )
        == 10
    )
