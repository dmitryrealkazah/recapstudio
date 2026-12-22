import json
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

import pytest

from backend.contracts import (
    AnalysisSettings,
    Frames,
    Issue,
    ModelVersion,
    Runtime,
    Source,
    Weights,
)
from backend.edit.subtitles import SubtitleAssembly
from backend.export.subtitles import _timestamp, export_subtitles
from backend.project import Draft
from backend.project.video import AdmittedVideo, Film
from backend.script import TextPhrase
from backend.subtitles import layout


# @verifies REQ-OUT-009
def test_srt_half_millisecond_rounds_up_without_ndf_offset() -> None:
    fps = Fraction(24000, 1001)
    assert _timestamp(12, fps) == "00:00:00,501"
    assert _timestamp(86400, fps) == "01:00:03,600"


# @verifies REQ-HIST-006
def test_silent_version_snapshot_and_stale_film(tmp_path: Path) -> None:
    path = tmp_path / "film.mkv"
    path.write_bytes(b"film")
    fps = Fraction(25)
    source = Source(
        str(path),
        4,
        path.stat().st_mtime_ns,
        0,
        "h264",
        32,
        32,
        1 / fps,
        0,
        25,
        fps,
    )
    video = AdmittedVideo(
        Film(source, "yuv420p", 8, fps, 25, ()),
        tuple(range(25)),
        fps,
    )
    model = ModelVersion("synthetic", "1")
    weights = Weights("test", 1, "a" * 64)
    draft = Draft(
        "Тест",
        2,
        path,
        mode="subtitles",
        reading_speed=12.5,
        line_limit=30,
        allow_silent=True,
        analysis=AnalysisSettings(model, 320, "fixed", 2, 4, 8192, 1536, 0.0, 1.0, 42),
    )
    phrases = layout((TextPhrase("a", 2, "Текст", 0),), fps, 12.5, 30)
    gap = Issue("gap", "a", Frames(0, 25), "Нет видео")

    def publish(pending: Path, final: Path) -> None:
        pending.rename(final)

    def build() -> Path:
        return export_subtitles(
            tmp_path,
            draft,
            SubtitleAssembly((), (gap,), phrases),
            video=video,
            track=None,
            runtime=Runtime(model, weights, weights, "test"),
            started_ns=perf_counter_ns(),
            stage_ms=(),
            cached_phrases=0,
            qwen_requests=0,
            cancelled=lambda: False,
            publish=publish,
        )

    folder = build()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Фильм изменился"):
        build()
    assert list((tmp_path / "exports").iterdir()) == [folder]
    report = json.loads((folder / "report.json").read_bytes())
    assert report["mode"] == "subtitles" and report["audio_track"] is None
    assert report["reading_speed"] == 12.5 and report["line_limit"] == 30
    assert report["gap_frames"] == report["duration_frames"] == 25
    assert report["clips"] == []
