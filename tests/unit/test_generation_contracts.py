"""Примеры T29 не проверяют реализацию команд, кэша или моделей."""

import json
from pathlib import Path
from typing import Any

import pytest

from backend.contracts.generation import (
    Dialogue,
    DialogueGenerated,
    Transcribed,
    TranscribeParams,
    Transcript,
)
from backend.models.speech_catalog import GIGAAM, WHISPER

FIXTURES = Path(__file__).parents[1] / "fixtures" / "generation"


def messages(name: str) -> list[dict[str, Any]]:
    text = (FIXTURES / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


@pytest.mark.parametrize("name", ["dialogue.jsonl", "outcomes.jsonl"])
def test_one_terminal_event_per_receipt(name: str) -> None:
    pending: dict[str, str] = {}
    active: dict[str, str] = {}
    stages = {"transcribe": "transcribe", "generateDialogue": "dialogue"}
    for msg in messages(name):
        if msg["type"] == "command":
            pending[msg["requestId"]] = msg["method"]
        elif msg["type"] == "response":
            method = pending.pop(msg["requestId"])
            if method in stages:
                active[msg["result"]["runId"]] = stages[method]
        else:
            assert msg["type"] == "event" and "buildId" not in msg
            assert active[msg["runId"]] == msg["stage"]
            if msg["event"] == "progress":
                assert 0 <= msg["current"] <= msg["total"]
                continue
            stage = active.pop(msg["runId"])
            success = "transcribed" if stage == "transcribe" else "dialogueGenerated"
            assert msg["event"] in (success, "stopped", "failed")
    assert not pending and not active


def test_same_track_two_bundles() -> None:
    exchange = messages("dialogue.jsonl")
    for bundle, start, end, tid in [(WHISPER, 0, 5, "t1"), (GIGAAM, 6, 10, "t2")]:
        params = TranscribeParams(
            inputRevision="film1",
            streamIndex=2,
            bundleId=bundle.model.bundle_id,
            revision=bundle.model.revision,
        )
        assert exchange[start]["params"] == params
        assert exchange[end - 2] == Transcribed(
            type="event",
            event="transcribed",
            stage="transcribe",
            runId=exchange[start + 1]["result"]["runId"],
            transcriptId=tid,
        )
        read = exchange[end - 1]
        assert read["method"] == "transcript"
        assert read["params"] in (params, {**params, "transcriptId": tid})
        transcript: Transcript = exchange[end]["result"]["transcript"]
        assert transcript["transcriptId"] == tid
        assert transcript["title"] == bundle.title
        assert transcript["streamIndex"] == params["streamIndex"]
        assert transcript["bundleId"] == params["bundleId"]
        assert transcript["revision"] == params["revision"]
        first, last = transcript["segments"]
        assert 0 <= first["startMs"] < first["endMs"] < last["startMs"]
        assert last["startMs"] < last["endMs"] == exchange[2]["total"]


def intervals(transcript: Transcript, dialogue: Dialogue) -> list[tuple[int, int]]:
    assert dialogue["transcriptId"] == transcript["transcriptId"]
    segments = {s["segmentId"]: s for s in transcript["segments"]}
    events = {e["eventId"]: e for e in dialogue["events"]}
    assert len(segments) == len(transcript["segments"])
    assert len(events) == len(dialogue["events"])
    for event in events.values():
        assert event["segmentIds"]
        for sid in event["segmentIds"]:
            if sid not in segments:
                raise ValueError(f"Неизвестный сегмент: {sid}")
    result = []
    for line in dialogue["lines"]:
        assert line["eventIds"]
        for eid in line["eventIds"]:
            for sid in events[eid]["segmentIds"]:
                segment = segments[sid]
                result.append((segment["startMs"], segment["endMs"]))
    return result


def test_script_reaches_last_segment_without_filling_pause() -> None:
    exchange = messages("dialogue.jsonl")
    transcript = exchange[5]["result"]["transcript"]
    params = {"inputRevision": "film1", "transcriptId": transcript["transcriptId"]}
    assert exchange[11]["params"] == params
    assert exchange[14] == DialogueGenerated(
        type="event",
        event="dialogueGenerated",
        stage="dialogue",
        runId=exchange[12]["result"]["runId"],
        dialogueId="d1",
    )
    assert exchange[15]["params"] == {**params, "dialogueId": "d1"}
    dialogue = exchange[16]["result"]["dialogue"]
    assert dialogue["dialogueId"] == "d1"
    assert intervals(transcript, dialogue) == [(400, 1800), (9000, 10000)]
    damaged = messages("damaged.json")[0]["result"]["dialogue"]
    with pytest.raises(ValueError, match="unknown"):
        intervals(transcript, damaged)


def test_missing_silent_stopped_failed() -> None:
    exchange = messages("outcomes.jsonl")
    assert exchange[0]["params"]["transcriptId"] == "unknown"
    assert exchange[1]["result"] == {"transcript": None}
    silent = exchange[6]["result"]["transcript"]
    assert silent["streamIndex"] == 3 and silent["segments"] == []
    assert silent["transcriptId"] == exchange[4]["transcriptId"]
    assert exchange[9]["method"] == "stop"
    assert exchange[10]["result"] == {"accepted": True}
    assert exchange[11]["runId"] == exchange[9]["params"]["runId"]
    assert exchange[11]["event"] == "stopped"
    assert exchange[-1]["event"] == "failed"
    assert exchange[-1]["error"]["code"] == "invalidDialogue"
