import json
import shutil
import wave
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any
from unittest.mock import Mock, patch

import pytest

from backend.cache import clear_cache
from backend.contracts import ipc
from backend.edit.subtitles import assemble_subtitles
from backend.pipeline import build
from backend.project import Draft, ProjectFile, create_project
from tests.fixtures.vertical import generate


@pytest.fixture
def opened(tmp_path: Path) -> ProjectFile:
    p = generate(tmp_path).project
    return create_project(
        tmp_path, Draft("Тест", p.radius_seconds, p.film, p.csv, p.voice_dir)
    )


def publish(pending: Path, final: Path) -> None:
    pending.rename(final)


def reply(text: str = '{"matches":[]}') -> dict[str, Any]:
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


def complete(opened: ProjectFile, events: list[ipc.Progress]) -> dict[str, Any]:
    result = build(opened, "run", Event(), events.append, publish)
    assert result["event"] == "completed", result
    directory = opened.path.parent / "exports" / result["buildId"]
    if opened.draft.mode == "narration":
        assert Path(result["timelineFile"]) == directory / "timeline.xml"
        assert (directory / "timeline.xml").is_file()
    else:
        assert "timelineFile" not in result
        assert "Синий фон" in (directory / "captions.srt").read_text("utf-8")
    report: dict[str, Any] = json.loads((directory / "report.json").read_bytes())
    assert report["build_id"] == result["buildId"]
    return report


# @verifies REQ-EDIT-005
# @verifies REQ-OUT-004
def test_empty_selection_and_new_voice(opened: ProjectFile) -> None:
    snapshot = opened.path.read_bytes()
    events: list[ipc.Progress] = []
    with patch("backend.pipeline.Server") as server:
        chat = server.return_value.__enter__.return_value.chat
        chat.return_value = reply()
        report = complete(opened, events)
        server.assert_called_once()
        server.return_value.__exit__.assert_called_once()
        assert report["clips"] == [] and report["gap_frames"] == 101
        assert [i["phrase_id"] for i in report["issues"]] == [
            "001",
            "002",
            "003",
            "004",
        ]
        for issue, phrase in zip(report["issues"], report["phrases"], strict=True):
            assert issue["reason"] and issue["kind"] == "gap"
            assert issue["timeline"] == {
                "start": phrase["start_frame"],
                "end": phrase["end_frame"],
            }
        with wave.open(report["narration_file"]) as wav:
            assert wav.getnframes() == 192384
        assert opened.path.read_bytes() == snapshot
        assert report["analysis"]["sampling"] == "dense"
        # @verifies REQ-HIST-004
        stages = ["validate", "audio", "windows", "selection", "edit", "export"]
        assert [name for name, ms in report["stage_ms"] if ms >= 0] == stages
        assert report["qwen_requests"] == chat.call_count > 0
        assert report["cached_phrases"] == 0
        assert [p["stage"] for p in events if "current" not in p] == stages

    # @verifies REQ-CACHE-004
    # @verifies REQ-MDL-006
    voice = opened.draft.voice_dir
    assert voice
    shutil.copyfile(voice / "003.wav", voice / "001.wav")
    events.clear()
    with (
        patch("backend.pipeline.Server") as server,
        patch("backend.shots._detect") as detect,
    ):
        again = complete(opened, events)
        server.assert_not_called()
        detect.assert_not_called()
    assert again["duration_samples"] == 192384 - 768
    assert again["qwen_requests"] == 0 and again["cached_phrases"] == 4
    # @verifies REQ-RUN-002
    assert [
        (e["current"], e["total"], e["phraseId"]) for e in events if "current" in e
    ] == [(i, 4, f"{i:03}") for i in range(1, 5)]


def match(body: dict[str, Any]) -> dict[str, Any]:
    schema = body["response_format"]["json_schema"]["schema"]["properties"]
    if "sequences" in schema:
        return reply('{"sequences":[]}')
    fields = schema["matches"]["items"]["properties"]
    frame = fields["from"]["enum"][0]
    return reply(
        json.dumps(
            {
                "matches": [
                    {
                        "id": fields["id"]["enum"][0],
                        "from": frame,
                        "to": frame,
                        "role": "direct",
                        "identity": "irrelevant",
                        "evidence": "Цифры",
                    }
                ]
            }
        )
    )


# @verifies REQ-RUN-005
# @verifies REQ-MDL-007
def test_stop_change_resume_subtitles(opened: ProjectFile) -> None:
    opened = opened.save(
        replace(opened.draft, mode="subtitles", allow_silent=True, voice_dir=None)
    )
    stop = Event()

    def interrupt(event: ipc.Progress) -> None:
        if event.get("current") == 3:
            stop.set()

    with (
        patch("backend.pipeline.Server") as server,
        patch("backend.pipeline.assemble_subtitles", wraps=assemble_subtitles) as edit,
    ):
        server.return_value.__enter__.return_value.chat.side_effect = match
        result = build(opened, "stop", stop, interrupt, publish)
        assert result["event"] == "stopped", result
        server.return_value.__exit__.assert_called_once()
        assert not (opened.path.parent / "exports").exists()
        # @verifies REQ-RUN-006
        # @verifies REQ-CACHE-007
        csv = opened.draft.csv
        assert csv
        csv.write_text(csv.read_text("utf-8").replace("005", "пять"), "utf-8")
        resumed = complete(opened, [])
        assert resumed["cached_phrases"] == 1
        assert resumed["mode"] == "subtitles" and resumed["clips"]
        clear_cache(opened)
        clean = complete(opened, [])
        assert clean["cached_phrases"] == 0
        first, second = edit.call_args_list
        assert first.kwargs["candidates"] == second.kwargs["candidates"]
        for key in ("clips", "issues", "phrases", "gap_frames"):
            assert resumed[key] == clean[key]


# @verifies REQ-SEL-008
def test_model_retry_failure(opened: ProjectFile) -> None:
    with patch("backend.pipeline.Server") as server:
        chat = server.return_value.__enter__.return_value.chat
        chat.side_effect = [reply(), reply("!"), reply("!")]
        result = build(opened, "bad", Event(), Mock(), publish)
        assert result["event"] == "failed"
        assert result["error"]["phraseId"] == "002"
        assert result["stage"] == "selection"
        assert chat.call_count == 3
        assert "Исправь" in str(chat.call_args)
        server.return_value.__exit__.assert_called_once()
        chat.side_effect = None
        chat.return_value = reply()
        assert complete(opened, [])["cached_phrases"] == 1


# @verifies REQ-PRJ-003
# @verifies REQ-CACHE-003
def test_changed_mkv(opened: ProjectFile) -> None:
    film = opened.draft.film
    assert film
    with patch("backend.pipeline.Server") as server:
        server.return_value.__enter__.return_value.chat.return_value = reply()
        complete(opened, [])
    film.write_bytes(b"bad")
    with (
        patch("backend.pipeline.analyze_windows") as analyze,
        patch("backend.pipeline.Server") as server,
    ):
        result = build(opened, "bad", Event(), Mock(), publish)
        assert result["event"] == "failed" and result["stage"] == "validate"
        assert "MKV" in result["error"]["message"]
        analyze.assert_not_called()
        server.assert_not_called()


# @verifies REQ-RUN-003
def test_unreadable_voice_before_search(opened: ProjectFile) -> None:
    voice = opened.draft.voice_dir
    assert voice
    (voice / "003.wav").write_bytes(b"bad")
    with (
        patch("backend.pipeline.analyze_windows") as analyze,
        patch("backend.pipeline.Server") as server,
    ):
        result = build(opened, "bad", Event(), Mock(), publish)
        assert result["event"] == "failed" and result["stage"] == "audio"
        assert result["error"]["phraseId"] == "003"
        analyze.assert_not_called()
        server.assert_not_called()


# @verifies REQ-RUN-005
def test_cancel_before_rename(opened: ProjectFile) -> None:
    stop = Event()

    def reject(pending: Path, final: Path) -> None:
        assert (pending / "report.json").is_file() and not final.exists()
        stop.set()
        raise InterruptedError

    with patch("backend.pipeline.Server") as server:
        server.return_value.__enter__.return_value.chat.return_value = reply()
        result = build(opened, "stop", stop, Mock(), reject)
    assert result["event"] == "stopped" and result["stage"] == "export"
    assert not list((opened.path.parent / "exports").iterdir())
    assert not list(opened.path.parent.glob(".export-*"))


# @verifies REQ-RUN-003
@pytest.mark.parametrize("failure", ["write", "project", "film", "duplicate"])
def test_no_publication(opened: ProjectFile, failure: str) -> None:
    def change(event: ipc.Progress) -> None:
        if event["stage"] == "export":
            if failure == "project":
                opened.save(replace(opened.draft, name="Другой"))
            if failure == "film":
                assert opened.draft.film
                opened.draft.film.write_bytes(b"bad")
            if failure == "duplicate":
                assert opened.draft.voice_dir
                (opened.draft.voice_dir / "001.mp3").touch()

    commit = Mock(side_effect=OSError("Нет места"))
    with patch("backend.pipeline.Server") as server:
        server.return_value.__enter__.return_value.chat.return_value = reply()
        result = build(opened, "bad", Event(), change, commit)
    assert result["event"] == "failed" and result["stage"] == "export", result
    if failure == "duplicate":
        assert result["error"]["phraseId"] == "001"
    else:
        assert "phraseId" not in result["error"]
    if failure == "write":
        assert result["error"]["message"] == "Нет места"
    else:
        commit.assert_not_called()
    assert not list((opened.path.parent / "exports").iterdir())


def test_voice_cleanup_after_publish(opened: ProjectFile) -> None:
    with (
        patch("backend.pipeline.Server") as server,
        patch("backend.pipeline.TemporaryDirectory") as directory,
        TemporaryDirectory(dir=opened.path.parent, prefix=".voice-") as temp,
    ):
        server.return_value.__enter__.return_value.chat.return_value = reply()
        directory.return_value.name = temp
        directory.return_value.cleanup.side_effect = PermissionError("WAV занят")
        report = complete(opened, [])
        directory.return_value.cleanup.assert_called_once()
        assert Path(report["narration_file"]).is_file()
