"""Для ручного импорта на Windows: python -m tests.integration.test_export."""

import json
import shutil
import tempfile
import wave
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

import pytest

from backend.audio import prepare_voice
from backend.contracts import (
    BuildReport,
    Frames,
    Issue,
    PhraseInterval,
    Placement,
    Runtime,
    Weights,
)
from backend.edit.assembly import Assembly, assemble
from backend.export import export_build
from tests.fixtures.vertical import (
    FPS,
    GAP,
    HEIGHT,
    PHRASE_INTERVALS,
    PLACEMENTS,
    RATE,
    WIDTH,
    Example,
    ffmpeg,
    generate,
)


def _materials(parent: Path) -> Example:
    example = generate(parent)
    film = example.project.film.with_name("Фильм со звуком.mkv")
    ffmpeg(
        "-i",
        str(example.project.film),
        "-f",
        "lavfi",
        "-i",
        "sine=f=110:d=5",
        "-c:v",
        "copy",
        "-c:a",
        "pcm_s16le",
        str(film),
    )
    return replace(example, project=replace(example.project, film=film))


def _build(example: Example, tail: bool) -> BuildReport:
    started = perf_counter_ns()
    project = example.project
    root = project.film.parent
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    phrases = example.phrases
    issues: tuple[Issue, ...] = (GAP,)
    placements: tuple[Placement, ...] = PLACEMENTS
    if tail:
        # Заменить только последний голос, сохранив 46848 отсчётов.
        new = project.voice_dir / "другой голос.wav"
        ffmpeg(
            "-f",
            "lavfi",
            "-i",
            f"sine=f=1500:r={RATE}",
            "-af",
            "atrim=end_sample=46848",
            str(new),
        )
        phrases = (*phrases[:-1], replace(phrases[-1], recording=new))
        placements = placements[:-1]
        issues = (*issues, Issue("gap", "004", Frames(76, 101), "Нет видео"))
    voice = prepare_voice(phrases, cache / f"{len(placements)}.wav")
    prepared = perf_counter_ns()
    result = assemble(
        video=project.film,
        fps=FPS,
        voice=voice,
        phrases=PHRASE_INTERVALS,
        placements=placements,
        issues=issues,
        candidates=example.candidates,
        selections=example.selections,
    )
    stages = (
        ("audio", (prepared - started) // 1_000_000),
        ("edit", (perf_counter_ns() - prepared) // 1_000_000),
    )
    return export_build(
        root,
        project,
        result,
        video_frames=125,
        width=WIDTH,
        height=HEIGHT,
        runtime=None,
        started_ns=started,
        stage_ms=stages,
        cached_phrases=0,
        qwen_requests=0,
    )


def _files(folder: Path) -> dict[Path, bytes]:
    return {f: f.read_bytes() for f in folder.rglob("*") if f.is_file()}


# @verifies REQ-OUT-008
# @verifies REQ-OUT-005
def test_two_versions(tmp_path: Path) -> None:
    example = _materials(tmp_path)
    root = example.project.film.parent
    originals = _files(root)
    first = _build(example, False)
    saved = _files(first.timeline_file.parent)
    second = _build(example, True)
    assert first.build_id != second.build_id
    assert first.narration_file.read_bytes() != second.narration_file.read_bytes()
    for version, count in ((first, 4), (second, 3)):
        assert (
            version.narration_file.read_bytes()
            == (root / "cache" / f"{count}.wav").read_bytes()
        )
    shutil.rmtree(root / "cache")
    assert _files(first.timeline_file.parent) == saved
    assert all(path.read_bytes() == content for path, content in originals.items())
    for report in (first, second):
        folder = root / "exports" / report.build_id
        assert report.timeline_file == folder / "timeline.xml"
        assert report.narration_file == folder / "narration.wav"
        assert (folder / "report.json").is_file()
        # @verifies REQ-OUT-003
        xml = ET.parse(report.timeline_file)
        assert xml.findtext("sequence/duration") == "101"
        assert len(xml.findall(".//audio/track")) == 1
        (a1,) = xml.findall(".//audio/track/clipitem")
        assert a1.findtext("file/pathurl") == report.narration_file.as_uri()
        assert [a1.findtext(k) for k in ("start", "end", "in", "out")] == [
            "0",
            "101",
            "0",
            "101",
        ]
        assert not xml.findall(".//video/track/clipitem/file/media/audio")
        with wave.open(str(report.narration_file), "rb") as wav:
            assert wav.getnframes() == report.duration_samples == 192384
            assert wav.getframerate() == RATE
    assert second.clips[-1].timeline.end == 66
    assert second.gap_frames == 35


# @verifies REQ-OUT-001
# @verifies REQ-OUT-002
def test_editable_video(tmp_path: Path) -> None:
    example = _materials(tmp_path)
    report = _build(example, False)
    xml = ET.parse(report.timeline_file).getroot()
    assert xml.tag == "xmeml" and xml.get("version") == "5"
    assert xml.findtext("sequence/timecode/string") == "01:00:00:00"
    assert xml.findtext("sequence/timecode/frame") == "90000"
    assert xml.findtext("sequence/timecode/displayformat") == "NDF"
    assert all(
        (r.findtext("timebase"), r.findtext("ntsc")) == ("25", "FALSE")
        for r in xml.iter("rate")
    )
    first, second, third = xml.findall(".//video/track/clipitem")
    assert first.findtext("file/pathurl") == example.project.film.as_uri()
    assert first.findtext("file/duration") == "125"
    assert first.findtext("file/media/video/samplecharacteristics/width") == str(WIDTH)
    for node in (first, second, third):
        assert node.findtext("duration") == "125"
        assert node.find("file[@id='film']") is not None
    # @verifies REQ-EDIT-010
    assert [
        [node.findtext(k) for k in ("start", "end", "in", "out")]
        for node in (first, second, third)
    ] == [["0", "51", "50", "101"], ["51", "66", "0", "15"], ["76", "101", "15", "40"]]


# @verifies REQ-OUT-007
# @verifies REQ-OUT-004
def test_report(tmp_path: Path) -> None:
    example = _materials(tmp_path)
    report = _build(example, False)
    data = json.loads(
        report.timeline_file.with_name("report.json").read_text(encoding="utf-8")
    )
    assert data["phrases"] == [asdict(p) for p in PHRASE_INTERVALS]
    assert data["clips"][0]["placements"] == [asdict(p) for p in PLACEMENTS[:2]]
    assert data["issues"] == [
        dict(asdict(GAP), start_timecode="01:00:02:16", end_timecode="01:00:03:01")
    ]
    assert data["gap_frames"] == 10
    assert data["narration_file"] == str(report.narration_file)
    assert data["timeline_file"] == str(report.timeline_file)
    assert data["runtime"] is None


# @verifies REQ-OUT-006
# @verifies REQ-HIST-003
def test_fractional_without_gaps(tmp_path: Path) -> None:
    example = generate(tmp_path)
    project = example.project
    root = project.film.parent
    film = root / "24.mkv"
    fps = Fraction(24000, 1001)
    ffmpeg("-i", str(project.film), "-vf", f"fps={fps}", "-c:v", "libx264", str(film))
    project = replace(project, film=film)
    voice = prepare_voice(example.phrases[:1], root / "track.wav")
    issue = Issue("identity", "001", Frames(23, 25), "Лицо в тени")
    result = assemble(
        video=film,
        fps=fps,
        voice=voice,
        phrases=(PhraseInterval("001", 0, 25),),
        placements=PLACEMENTS[:1],
        issues=(issue,),
        candidates=example.candidates,
        selections=example.selections,
    )
    runtime = Runtime(
        project.analysis.model,
        Weights("a", 1, "a" * 64),
        Weights("b", 2, "b" * 64),
        "build-1",
    )
    report = export_build(
        root,
        project,
        result,
        video_frames=120,
        width=WIDTH,
        height=HEIGHT,
        runtime=runtime,
        started_ns=perf_counter_ns() - 40_000_000,
        stage_ms=(("edit", 35),),
        cached_phrases=1,
        qwen_requests=3,
    )
    xml = ET.parse(report.timeline_file)
    assert xml.findtext("sequence/timecode/frame") == "86400"
    assert all(
        (r.findtext("timebase"), r.findtext("ntsc")) == ("24", "TRUE")
        for r in xml.iter("rate")
    )
    data = json.loads(
        report.timeline_file.with_name("report.json").read_text(encoding="utf-8")
    )
    assert data["fps"] == {"numerator": 24000, "denominator": 1001}
    assert data["start_timecode"] == "01:00:00:00" and not data["drop_frame"]
    assert data["issues"] == [
        dict(asdict(issue), start_timecode="01:00:00:23", end_timecode="01:00:01:01")
    ]
    # @verifies REQ-HIST-004
    assert data["gap_frames"] == 0
    assert data["cached_phrases"] == 1 and data["qwen_requests"] == 3
    assert data["total_ms"] >= 40
    assert data["stage_ms"][0] == ["edit", 35] and data["stage_ms"][1][0] == "export"
    # @verifies REQ-HIST-005
    assert data["analysis"] == asdict(project.analysis)
    assert data["runtime"] == asdict(runtime)
    assert data["radius_seconds"] == project.radius_seconds


# @verifies REQ-OUT-008
def test_failed_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    example = _materials(tmp_path)
    root = example.project.film.parent
    _build(example, False)
    saved = _files(root / "exports")

    def fail(path: Path, text: str, *, encoding: str) -> int:
        assert path.name == "report.json"
        path.write_bytes(b"{")
        raise OSError("Нет места")

    monkeypatch.setattr(Path, "write_text", fail)
    with pytest.raises(OSError, match="Нет места"):
        _build(example, True)
    assert _files(root / "exports") == saved
    assert not list(root.glob(".export-*"))


# @verifies REQ-OUT-003
def test_empty_video_and_blocked_rate(tmp_path: Path) -> None:
    example = generate(tmp_path)
    project = example.project
    root = project.film.parent
    result = assemble(
        video=project.film,
        fps=FPS,
        voice=example.expected.voice,
        phrases=PHRASE_INTERVALS,
        placements=(),
        candidates={},
        selections={},
        issues=tuple(
            Issue("gap", p.phrase_id, Frames(p.start_frame, p.end_frame), "Нет кадров")
            for p in PHRASE_INTERVALS
        ),
    )

    def publish(value: Assembly) -> BuildReport:
        return export_build(
            root,
            project,
            value,
            video_frames=125,
            width=WIDTH,
            height=HEIGHT,
            runtime=None,
            started_ns=perf_counter_ns(),
            stage_ms=(),
            cached_phrases=0,
            qwen_requests=0,
        )

    with pytest.raises(ValueError, match="частота"):
        publish(replace(result, plan=replace(result.plan, fps=Fraction(2997, 125))))
    assert not (root / "exports").exists()
    report = publish(result)
    xml = ET.parse(report.timeline_file)
    assert not xml.findall(".//video/track/clipitem")
    assert xml.findtext(".//audio/track/clipitem/end") == "101"
    assert report.gap_frames == 101


if __name__ == "__main__":
    example = _materials(Path(tempfile.mkdtemp(prefix="Проверка T08 ")))
    for tail in (False, True):
        print(_build(example, tail).timeline_file)
    shutil.rmtree(example.project.film.parent / "cache")
