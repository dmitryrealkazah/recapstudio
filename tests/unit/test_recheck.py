import json
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json
from backend.generation.recheck import generate_recheck
from backend.generation.recheck_frames import _positions
from backend.inference.server import Cancelled, ServerError
from backend.project import ProjectFile


def _check(
    fields: Json,
    stop: Event,
    *,
    compare: bool = False,
    retry: bool = False,
    cancel: str = "",
    calls: list[Json] | None = None,
    uncertain: bool = False,
) -> Json:
    speech = Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=0,
        segments=[
            {
                "segmentId": "s1",
                "startMs": 100,
                "endMs": 200,
                "text": "Катя, Лена беременна.",
            }
        ],
    )
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[{"eventId": "e1", "segmentIds": ["s1"], "text": "Катя беременна."}],
    )
    answer: Json = {
        "status": "uncertain" if uncertain else "confirmed",
        "answer": "Беременна Лена, не Катя.",
        "speaker": "",
        "addressee": "Катя",
        "subject": "Лена",
        "actor": "",
        "knowledge": "",
        "alternatives": [],
        "segmentIds": ["s1"],
        "frameIds": [],
    }
    review: Json = {
        "status": "conflict",
        "level": "событие",
        "correction": "Кате сообщили о беременности Лены.",
        "eventIds": ["e1"],
        "sceneIds": [],
    }
    attempts = 0

    def reply(request: Json) -> Json:
        nonlocal attempts
        if calls is not None:
            calls.append(request)
        if cancel == "chat":
            stop.set()
        data = json.loads(request["messages"][1]["content"])
        second = "primary" in data
        result = review if second else answer
        if second == compare:
            attempts += 1
            if not retry or attempts == 1:
                result = {**result, **fields}
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
            ]
        }

    with patch("backend.generation.recheck.connect") as connect:
        connect.return_value.__enter__.return_value.chat.side_effect = reply
        return generate_recheck(
            Mock(spec=ProjectFile),
            story,
            speech,
            "e1",
            "Кто беременна?",
            False,
            None,
            None,
            None,
            None,
            stop,
            lambda current, total: stop.set() if cancel == "between" else None,
        )


# @verifies REQ-REV-003
def test_addressee_is_not_subject() -> None:
    calls: list[Json] = []
    result = _check({}, Event(), calls=calls)
    first, second = calls
    sources = json.loads(first["messages"][1]["content"])
    assert sources["targetSegmentIds"] == ["s1"] and "events" not in sources
    assert (
        json.loads(second["messages"][1]["content"])["events"][0]["text"]
        == "Катя беременна."
    )
    schema = first["response_format"]["json_schema"]["schema"]["properties"]
    assert schema["frameIds"]["maxItems"] == 0
    assert schema["segmentIds"]["items"]["enum"] == ["s1"]
    versions = second["response_format"]["json_schema"]["schema"]["properties"]
    assert versions["eventIds"]["items"]["enum"] == ["e1"]
    assert versions["sceneIds"]["maxItems"] == 0
    assert (result["addressee"], result["subject"], result["speaker"]) == (
        "Катя",
        "Лена",
        "",
    )
    assert result["level"] == "событие" and result["segmentIds"] == ["s1"]
    assert result["correction"] == "Кате сообщили о беременности Лены."


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("fields", "compare"),
    [
        ({"segmentIds": []}, False),
        ({"segmentIds": ["s2"]}, False),
        ({"frameIds": ["f1"]}, False),
        ({"eventIds": ["e2"]}, True),
        ({"eventIds": []}, True),
        ({"sceneIds": [1]}, True),
        ({"segmentIds": ["s1", "s1"]}, False),
        ({"status": "uncertain"}, True),
        ({"correction": " "}, True),
        ({"level": ""}, True),
        ({"answer": None}, False),
        ({"frames": []}, False),
        ({"speaker": "P034"}, False),
        ({"addressee": "s1"}, False),
        ({"actor": "Р102 (мать)"}, False),
        ({"subject": "Другой персонаж"}, True),
    ],
)
def test_reject_unfounded_or_invalid_correction(fields: Json, compare: bool) -> None:
    calls: list[Json] = []
    with pytest.raises(ServerError, match="Повторно.*ссылки"):
        _check(fields, Event(), compare=compare, calls=calls)
    assert len(calls) == (3 if compare else 2)


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("fields", "compare"),
    [
        ({"speaker": "P034"}, False),
        ({"segmentIds": ["s99"]}, False),
        ({"sceneIds": ["e1"]}, True),
    ],
)
def test_retry_only_invalid_stage(fields: Json, compare: bool) -> None:
    calls: list[Json] = []
    result = _check(fields, Event(), compare=compare, retry=True, calls=calls)
    assert result["subject"] == "Лена" and result["status"] == "conflict"
    assert len(calls) == 3
    assert "Ответ неверен" in calls[2 if compare else 1]["messages"][0]["content"]


# @verifies REQ-REV-003
def test_versions_cannot_upgrade_uncertainty() -> None:
    calls: list[Json] = []
    with pytest.raises(ServerError, match="сверка версий"):
        _check({}, Event(), uncertain=True, calls=calls)
    assert len(calls) == 3
    schema = calls[1]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["status"]["enum"] == ["uncertain"]


# @verifies REQ-REV-003
@pytest.mark.parametrize("when", ["chat", "between"])
def test_cancel_before_and_during_chat(when: str) -> None:
    stop = Event()
    calls: list[Json] = []
    with pytest.raises(Cancelled):
        _check({}, stop, cancel=when, calls=calls)
    with pytest.raises(Cancelled):
        _check({}, stop, calls=calls)
    assert len(calls) == 1


# @verifies REQ-REV-002
def test_bounded_sampling_and_close_anchors() -> None:
    points = _positions(100, 100000, {100, 100000}, 5)
    assert len(points) == 12 and points == sorted(set(points))
    assert points[0] == 100 and points[-1] == 100000 and 50050 in points
    assert _positions(1, 3, {1, 3}, 5) == [1, 2, 3]
    assert _positions(49, 54, {50, 54}, 5) == [49, 50, 52, 54]
    assert _positions(49, 59, {50, 54, 58}, 5) == [49, 50, 52, 54, 56, 58, 59]
    assert _positions(1, 1, {1}, 5) == [1]
    original = set(range(0, 100, 2))
    assert set(_positions(0, 98, original, 5)) - original
