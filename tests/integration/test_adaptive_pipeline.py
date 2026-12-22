import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import pytest

from backend import shots
from backend.contracts import CheckedRegion, Frames, Match, QwenInput, Selection, ipc
from backend.models.profiles import default_settings
from backend.pipeline import build
from backend.project import AdmittedVideo, Draft, ProjectFile, create_project
from tests.fixtures.vertical import ffmpeg, generate


def project(tmp_path: Path, mode: str) -> ProjectFile:
    p = generate(tmp_path).project
    film = tmp_path / "long.mkv"
    ffmpeg(
        "-f", "lavfi", "-i", "color=s=160x90:r=25:d=110", "-c:v", "libx264", str(film)
    )
    p.csv.write_text(
        "id;time;text\n001;00:00:01.000;До\n002;00:00:40.000;Цель\n"
        "003;00:01:20.000;После\n004;00:01:25.000;Финал\n",
        "utf-8",
    )
    return create_project(
        tmp_path,
        Draft(
            "Поиск",
            15,
            film,
            p.csv,
            p.voice_dir if mode == "narration" else None,
            replace(default_settings(), sampling="fixed"),
            mode=mode,
            allow_silent=mode == "subtitles",
            adaptive_search=True,
        ),
    )


def detect(
    video: AdmittedVideo, frames: Frames, checkpoint: Callable[[], None]
) -> CheckedRegion:
    checkpoint()
    cuts = tuple(i for i in (1000, 1010) if frames.start <= i < frames.end)
    return CheckedRegion(
        video.film.source, shots.DETECTOR_VERSION, shots.DETECTOR_SETTINGS, frames, cuts
    )


def evaluate(
    server: object,
    query: QwenInput,
    png: Mapping[str, bytes],
    *,
    on_request: Callable[[], None],
) -> Selection:
    on_request()
    candidate = query.candidates[0]
    if query.target.text == "Цель":
        assert query.previous and query.previous.text == "До"
        assert query.following and query.following.text == "После"
        candidate = next(
            c for c in query.candidates if c.available == Frames(1000, 1010)
        )
    frame = candidate.images[0].frame
    match = Match(
        candidate.candidate_id, Frames(frame, frame + 1), "direct", "irrelevant", "Тест"
    )
    return Selection((match,), ())


def complete(opened: ProjectFile, events: list[ipc.Progress]) -> dict[str, Any]:
    def publish(pending: Path, final: Path) -> None:
        pending.rename(final)

    result = build(opened, "run", Event(), events.append, publish)
    assert result["event"] == "completed", result
    directory = opened.path.parent / "exports" / result["buildId"]
    report: dict[str, Any] = json.loads((directory / "report.json").read_bytes())
    return report


# @verifies REQ-SEL-009
# @verifies REQ-CACHE-006
@pytest.mark.parametrize("mode", ["subtitles", "narration"])
def test_retry_partial_only(tmp_path: Path, mode: str) -> None:
    opened = project(tmp_path, mode)
    events: list[ipc.Progress] = []
    with (
        patch("backend.shots._detect", side_effect=detect),
        patch("backend.pipeline.Server") as server,
        patch("backend.vision.evaluate", side_effect=evaluate),
    ):
        report = complete(opened, events)
        # @verifies REQ-MDL-006
        server.assert_called_once()
        server.return_value.__exit__.assert_called_once()
    assert report["search_passes"] == [[15, 4], [30, 1], [60, 1], [120, 1]]
    assert report["qwen_requests"] == 7
    assert report["radius_seconds"] == 15
    assert [e["phraseId"] for e in events if "current" in e] == [
        "001",
        "002",
        "003",
        "004",
        "002",
        "002",
        "002",
    ]
    assert [stage for stage, ms in report["stage_ms"]] == [
        "validate",
        "audio",
        "windows",
        "selection",
        "edit",
        "export",
    ]
    # @verifies REQ-SUB-002
    if mode == "subtitles":
        assert report["gap_frames"] == 0
        _, target, following, _ = report["phrases"]
        assert (
            target["start_frame"] + 10
            == target["end_frame"]
            == following["start_frame"]
        )
    else:
        assert report["gap_frames"] == 16
    with (
        patch("backend.pipeline.Server") as server,
        patch("backend.shots._detect") as detector,
    ):
        cached = complete(opened, [])
        detector.assert_not_called()
        server.assert_not_called()
    assert cached["cached_phrases"] == 7 and cached["qwen_requests"] == 0
    assert cached["clips"] == report["clips"]
    # При фиксированном радиусе контекст второй строки тот же, что в
    # последнем проходе по одной реплике; остальные окна изменились.
    fixed = opened.save(
        replace(opened.draft, adaptive_search=False, radius_seconds=120)
    )
    with (
        patch("backend.pipeline.Server"),
        patch("backend.vision.evaluate", side_effect=evaluate),
    ):
        single = complete(fixed, [])
    assert single["search_passes"] == []
    assert single["cached_phrases"] == 1 and single["qwen_requests"] == 3


# @verifies REQ-SEL-009
# @verifies REQ-CACHE-006
def test_identical_windows_reuse_selection(tmp_path: Path) -> None:
    p = generate(tmp_path).project
    opened = create_project(
        tmp_path,
        Draft("Короткий фильм", 15, p.film, p.csv, p.voice_dir, adaptive_search=True),
    )
    with patch("backend.pipeline.Server") as server:
        chat = server.return_value.__enter__.return_value.chat
        chat.return_value = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"matches":[]}'}}
            ]
        }
        report = complete(opened, [])
        assert report["search_passes"] == [[15, 4], [30, 4], [60, 4], [120, 4]]
        assert report["cached_phrases"] == 12
        assert report["qwen_requests"] == chat.call_count == 4
        server.assert_called_once()


# @verifies REQ-RUN-005
def test_cancel_expansion(tmp_path: Path) -> None:
    opened = project(tmp_path, "subtitles")
    stop = Event()
    publish = Mock()
    windows = 0

    def cancel(event: ipc.Progress) -> None:
        nonlocal windows
        if event["stage"] == "windows":
            windows += 1
            if windows == 2:
                stop.set()

    with (
        patch("backend.shots._detect", side_effect=detect),
        patch("backend.pipeline.Server"),
        patch("backend.vision.evaluate", side_effect=evaluate),
    ):
        result = build(opened, "run", stop, cancel, publish)
    assert result["event"] == "stopped" and result["stage"] == "windows", result
    publish.assert_not_called()
