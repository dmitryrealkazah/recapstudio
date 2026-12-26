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


def _check(fields: Json, stop: Event, cancel: bool = False) -> Json:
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
        "status": "conflict",
        "answer": "Беременна Лена, не Катя.",
        "level": "событие",
        "correction": "Кате сообщили о беременности Лены.",
        "speaker": "",
        "addressee": "Катя",
        "subject": "Лена",
        "actor": "",
        "knowledge": "",
        "alternatives": [],
        "segmentIds": ["s1"],
        "eventIds": ["e1"],
        "sceneIds": [],
        "frameIds": [],
    }
    answer.update(fields)

    def reply(request: Json) -> Json:
        if cancel:
            stop.set()
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(answer)}}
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
            Mock(),
        )


# @verifies REQ-REV-003
def test_addressee_is_not_subject() -> None:
    result = _check({}, Event())
    assert (result["addressee"], result["subject"], result["speaker"]) == (
        "Катя",
        "Лена",
        "",
    )
    assert result["level"] == "событие" and result["segmentIds"] == ["s1"]
    assert result["correction"] == "Кате сообщили о беременности Лены."


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    "fields",
    [
        {"segmentIds": []},
        {"segmentIds": ["s2"]},
        {"frameIds": ["f1"]},
        {"eventIds": ["e2"]},
        {"sceneIds": [1]},
        {"segmentIds": ["s1", "s1"]},
        {"status": "uncertain"},
        {"correction": " "},
        {"level": ""},
        {"answer": None},
        {"frames": []},
    ],
)
def test_reject_unfounded_or_invalid_correction(fields: Json) -> None:
    with pytest.raises(ServerError, match="ссылки"):
        _check(fields, Event())


# @verifies REQ-REV-003
def test_cancel_before_and_during_chat() -> None:
    stop = Event()
    with pytest.raises(Cancelled):
        _check({}, stop, cancel=True)
    with pytest.raises(Cancelled):
        _check({}, stop)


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
