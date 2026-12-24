import json
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Dialogue, StoryEvent, Transcript
from backend.generation.scenes import generate_scenes, validate_scenes
from backend.inference.server import Cancelled, ContextOverflow, Server, ServerError


def _dialogue(count: int = 2) -> Dialogue:
    return Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            StoryEvent(
                eventId=f"e{i}",
                text="Машина уехала.",
                segmentIds=[],
                frames=[{"frameId": f"F{i}", "timeMs": i * 100}],
            )
            for i in range(count)
        ],
    )


_TRANSCRIPT = Transcript(
    transcriptId="t",
    title="Тест",
    bundleId="test",
    revision="1",
    streamIndex=0,
    segments=[],
)
_BLOCK = {"text": "Машина уехала.", "eventIds": ["e0", "e1"]}
_CARD = {
    "title": "Отъезд",
    "summary": "Машина уехала.",
    "importance": "low",
    "blocks": [_BLOCK],
}


# @verifies REQ-SCN-002
@pytest.mark.parametrize(
    "refs", [[], "e0", ["e0"], ["e1", "e0"], ["e0", "e0"], ["e0", "e2"], [["e0"], "e1"]]
)
def test_invalid_coverage(refs: object) -> None:
    with pytest.raises(ValueError):
        validate_scenes(
            [{**_CARD, "blocks": [{**_BLOCK, "eventIds": refs}]}], _dialogue()
        )


# @verifies REQ-SCN-003
@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {},
        [_BLOCK],
        [{**_CARD, "title": " "}],
        [{**_CARD, "summary": 3}],
        [{**_CARD, "importance": "important"}],
        [{**_CARD, "blocks": []}],
        [{**_CARD, "blocks": [{**_BLOCK, "text": "\t"}]}],
        [{**_CARD, "startMs": 0}],
        [{**_CARD, "blocks": [{**_BLOCK, "frames": []}]}],
    ],
)
def test_invalid_shape(value: object) -> None:
    with pytest.raises(ValueError):
        validate_scenes(value, _dialogue())


# @verifies REQ-SCN-002
@pytest.mark.parametrize(
    "content",
    [
        "{",
        '{"join":false,"join":false,"groups":[{"end":1,"text":"Отъезд"}]}',
        '{"join":true,"groups":[{"end":1,"text":"Отъезд"}]}',
        '{"join":false,"groups":[{"end":true,"text":"Отъезд"}]}',
        '{"join":false,"groups":[{"end":2,"text":"Отъезд"}]}',
        '{"join":false,"groups":[{"end":1,"text":"Отъезд"},{"end":1,"text":"Отъезд"}]}',
        '{"join":false,"groups":[{"end":1,"text":"P001 уезжает"}]}',
        '{"join":false,"groups":[{"end":1,"text":"Departure"}]}',
    ],
)
def test_corrupt_response_is_bounded(content: str) -> None:
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
    with (
        patch.object(Server, "chat", return_value=reply) as chat,
        pytest.raises(ServerError, match="блоки"),
    ):
        generate_scenes(_dialogue(1), _TRANSCRIPT, Event(), Mock())
    assert chat.call_count == 2


# @verifies REQ-SCN-001
def test_cancel_after_block_before_cards() -> None:
    stop = Event()
    # Два соседних кадра одного отъезда переданы как одна запись.
    content = json.dumps({"join": False, "groups": [{"end": 1, "text": "Отъезд"}]})
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}

    def progress(done: int, total: int) -> None:
        if done == total // 2:
            stop.set()

    with (
        patch.object(Server, "chat", return_value=reply) as chat,
        pytest.raises(Cancelled),
    ):
        generate_scenes(_dialogue(), _TRANSCRIPT, stop, progress)
    assert chat.call_count == 1


def test_invalid_input_never_reaches_qwen() -> None:
    dialogue = _dialogue(1)
    with patch.object(Server, "chat") as chat:
        dialogue["events"][0]["segmentIds"] = ["missing"]
        with pytest.raises(ValueError, match="фразы"):
            generate_scenes(dialogue, _TRANSCRIPT, Event(), Mock())
        dialogue["events"][0]["segmentIds"] = []
        dialogue["events"][0]["text"] = "я" * 9000
        with pytest.raises(ContextOverflow):
            generate_scenes(dialogue, _TRANSCRIPT, Event(), Mock())
        chat.assert_not_called()
