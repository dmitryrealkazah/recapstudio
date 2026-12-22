import json
import shutil
import subprocess
import wave
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from uuid import UUID

import pytest

from backend.contracts import (
    AnalysisSettings,
    Clip,
    Frames,
    Issue,
    ModelVersion,
    Placement,
    Runtime,
    Weights,
)
from backend.edit.subtitles import SubtitleAssembly
from backend.export.subtitles import export_subtitles
from backend.project import Draft
from backend.project.video import AdmittedVideo, admit_video, audio_tracks
from backend.script import TextPhrase
from backend.subtitles import layout

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="Нужны FFmpeg и FFprobe",
)

MODEL = ModelVersion("synthetic", "1")
SETTINGS = AnalysisSettings(MODEL, 320, "fixed", 2, 4, 8192, 1536, 0.0, 1.0, 42)
RUNTIME = Runtime(MODEL, Weights("a", 1, "a" * 64), Weights("b", 2, "b" * 64), "test")


def _film(root: Path, sound: bool) -> AdmittedVideo:
    path = root / "Тест.mkv"
    rate = "25" if sound else "24000/1001"
    audio = ["-f", "lavfi", "-i", "sine=d=2", "-c:a", "pcm_s16le"] if sound else []
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=s=32x32:r={rate}:d=2",
            *audio,
            "-c:v",
            "libx264",
            str(path),
        ],
        check=True,
    )
    return admit_video(path)


def _publish(pending: Path, final: Path) -> None:
    assert pending.parent == final.parent.parent
    assert not final.exists()
    pending.rename(final)


def _build(
    video: AdmittedVideo,
    publish: Callable[[Path, Path], None] = _publish,
    cancelled: Callable[[], bool] = lambda: False,
) -> Path:
    film = Path(video.film.source.normalized_path)
    tracks = audio_tracks(film)
    draft = Draft(
        "Пример",
        8,
        film,
        analysis=SETTINGS,
        mode="subtitles",
        reading_speed=20,
        line_limit=5,
        allow_silent=not tracks,
    )
    phrases = layout(
        (
            TextPhrase("a", 2, "Старт", 0),
            TextPhrase("b", 3, "Быстрее! Стоп!", 0),
            TextPhrase("c", 4, "Конец", 0),
        ),
        video.timeline_fps,
        draft.reading_speed,
        draft.line_limit,
        {"a": 25, "b": 1, "c": 0},
    )
    end = phrases[1].end_frame
    placements = tuple(
        Placement(
            p.phrase_id,
            "candidate",
            "shot",
            Frames(5 + p.start_frame, 5 + p.end_frame),
            Frames(p.start_frame, p.end_frame),
        )
        for p in phrases[:2]
    )
    clip = Clip("clip", Frames(5, 5 + end), Frames(0, end), placements)
    issues = (
        Issue("identity", "a", Frames(0, 4), "Не видно лица"),
        Issue("gap", "c", Frames(end, phrases[-1].end_frame), "Нет видео"),
    )
    return export_subtitles(
        film.parent,
        draft,
        SubtitleAssembly((clip,), issues, phrases),
        video=video,
        track=tracks[0] if tracks else None,
        runtime=RUNTIME,
        started_ns=perf_counter_ns() - 3_000_000,
        stage_ms=(("search", 3),),
        cached_phrases=1,
        qwen_requests=2,
        cancelled=cancelled,
        publish=publish,
    )


# @verifies REQ-AUD-006
# @verifies REQ-OUT-001
def test_plan_with_full_film_audio(tmp_path: Path) -> None:
    video = _film(tmp_path, True)
    folder = _build(video)
    film = tmp_path / "Тест.mkv"
    report = json.loads((folder / "report.json").read_bytes())
    assert Path(report["film"]) == film.resolve()
    assert report["film_size"] == film.stat().st_size
    assert report["film_mtime_ns"] == film.stat().st_mtime_ns
    assert report["start_timecode"] == "01:00:00:00" and not report["drop_frame"]
    assert report["fps"] == {"numerator": 25, "denominator": 1}
    assert report["duration_frames"] == 51
    with wave.open(str(folder / "film.wav")) as audio:
        assert audio.getnframes() == 96000
    # @verifies REQ-OUT-007
    (clip,) = report["clips"]
    assert clip["source"] == {"start": 5, "end": 31}
    assert [(p["phrase_id"], p["timeline"]) for p in clip["placements"]] == [
        ("a", {"start": 0, "end": 25}),
        ("b", {"start": 25, "end": 26}),
    ]
    # @verifies REQ-HIST-004
    assert report["stage_ms"][0] == ["search", 3]
    assert report["stage_ms"][1][0] == "export"
    assert report["total_ms"] >= 3 + report["stage_ms"][1][1]
    assert (report["cached_phrases"], report["qwen_requests"]) == (1, 2)
    assert report["gap_frames"] == 25
    # @verifies REQ-HIST-005
    assert report["analysis"] == asdict(SETTINGS) and report["radius_seconds"] == 8
    assert report["runtime"] == asdict(RUNTIME)
    # @verifies REQ-HIST-006
    assert report["mode"] == "subtitles"
    assert (report["reading_speed"], report["line_limit"]) == (20, 5)
    assert report["audio_track"] == asdict(audio_tracks(film)[0])


# @verifies REQ-OUT-004
# @verifies REQ-OUT-006
def test_final_intervals_and_warnings(tmp_path: Path) -> None:
    report = json.loads((_build(_film(tmp_path, True)) / "report.json").read_bytes())
    issues = {i["kind"]: i for i in report["issues"]}
    assert len(report["issues"]) == 4
    for kind, pid, start, end, reason in [
        ("identity", "a", 0, 4, "Не видно лица"),
        ("gap", "c", 26, 51, "Нет видео"),
    ]:
        assert issues[kind]["phrase_id"] == pid
        assert issues[kind]["reason"] == reason
        assert issues[kind]["timeline"] == {"start": start, "end": end}
    # @verifies REQ-OUT-010
    short = issues["shortened"]
    assert (short["target_seconds"], short["actual_seconds"]) == (1, 0.04)
    assert report["gap_frames"] == 25
    # @verifies REQ-OUT-013
    warning = issues["subtitle"]
    for issue in short, warning:
        assert issue["phrase_id"] == "b"
        assert issue["timeline"] == {"start": 25, "end": 26}
        assert issue["start_timecode"] == "01:00:01:00"
        assert issue["end_timecode"] == "01:00:01:01"
    (cue,) = report["phrases"][1]["cues"]
    assert (cue["start_frame"], cue["end_frame"]) == (25, 26)
    assert len(cue["warnings"]) == 3
    assert all(reason in warning["reason"] for reason in cue["warnings"])


# @verifies REQ-OUT-009
def test_silent_fractional_nearest_ms_with_tail_gap(tmp_path: Path) -> None:
    folder = _build(_film(tmp_path, False))
    assert not (folder / "film.wav").exists()
    report = json.loads((folder / "report.json").read_bytes())
    assert report["audio_track"] is None
    assert report["fps"] == {"numerator": 24000, "denominator": 1001}
    # @verifies REQ-SUB-010
    # @verifies REQ-SUB-003
    (clip,) = report["clips"]
    assert clip["source"] == {"start": 5, "end": 31}
    assert clip["timeline"] == {"start": 0, "end": 26}
    assert [(p["phrase_id"], p["timeline"]) for p in clip["placements"]] == [
        ("a", {"start": 0, "end": 25}),
        ("b", {"start": 25, "end": 26}),
    ]
    (gap,) = [i for i in report["issues"] if i["kind"] == "gap"]
    assert gap["phrase_id"] == "c" and gap["timeline"] == {"start": 26, "end": 50}
    assert report["gap_frames"] == 24 and report["duration_frames"] == 50
    expected = [
        ("a", "Старт", 0, 25),
        ("b", "Быстрее!\nСтоп!", 25, 26),
        ("c", "Конец", 26, 50),
    ]
    for phrase, (pid, text, start, end) in zip(
        report["phrases"], expected, strict=True
    ):
        (cue,) = phrase["cues"]
        assert phrase["phrase_id"] == pid and cue["text"] == text
        assert phrase["start_frame"] == cue["start_frame"] == start
        assert phrase["end_frame"] == cue["end_frame"] == end
    captions = (folder / "captions.srt").read_bytes()
    assert report["srt_sha256"] == sha256(captions).hexdigest()
    assert captions.decode() == (
        "1\n00:00:00,000 --> 00:00:01,043\nСтарт\n\n"
        "2\n00:00:01,043 --> 00:00:01,084\nБыстрее!\nСтоп!\n\n"
        "3\n00:00:01,084 --> 00:00:02,085\nКонец\n\n"
    )


# @verifies REQ-OUT-008
# @verifies REQ-OUT-005
def test_failed_publication_and_cancel_keep_versions(tmp_path: Path) -> None:
    video = _film(tmp_path, True)
    film = tmp_path / "Тест.mkv"
    original = film.read_bytes()
    first = _build(video)
    assert UUID(first.name).hex == first.name
    snapshot = {p: p.read_bytes() for p in first.iterdir()}
    second = _build(video)
    assert first != second

    def fail(pending: Path, final: Path) -> None:
        assert (pending / "report.json").is_file() and not final.exists()
        raise OSError("Не удалось опубликовать")

    with pytest.raises(OSError, match="опубликовать"):
        _build(video, fail)
    with pytest.raises(InterruptedError):
        _build(video, cancelled=lambda: any(tmp_path.glob(".export-*/report.json")))
    assert not list(tmp_path.glob(".export-*"))
    assert set((tmp_path / "exports").iterdir()) == {first, second}
    assert {p: p.read_bytes() for p in first.iterdir()} == snapshot
    assert film.read_bytes() == original
