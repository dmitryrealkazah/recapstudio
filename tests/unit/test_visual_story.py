import json
from contextlib import nullcontext
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Segment, StoryEvent, Transcript
from backend.generation import visual_story
from backend.generation.story_frames import StoryBatch, StoryFrame
from backend.inference.server import Cancelled, ContextOverflow, ServerError


def _reply(content: str) -> dict[str, object]:
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


def _event(ref: str) -> dict[str, object]:
    return _reply(json.dumps({"events": [{"text": "Он вошёл.", "sourceIds": [ref]}]}))


def _group() -> StoryBatch:
    return StoryBatch((StoryFrame("f23", 920, b"one"),), (), 0, 1000)


# @verifies REQ-GEN-011
@pytest.mark.parametrize(
    "invalid",
    [
        _event("F2"),
        _event("S1"),
        _reply('{"events":[{"sourceIds":[],"text":"Вышел."}]}'),
        _reply('{"events":[{"sourceIds":["F1","F1"],"text":"Вышел."}]}'),
        _reply('{"events":[{"sourceIds":["F1"],"text":"Вышел.","timeMs":42}]}'),
        _reply('{"events":[{"sourceIds":["F1"],"text":" "}]}'),
        _reply('{"events":[],"events":[]}'),
        _reply('{"events":['),
        _reply("null"),
        {"choices": [{"finish_reason": "length"}]},
    ],
)
def test_invalid_is_not_an_empty_scene(invalid: object) -> None:
    server = Mock()
    server.chat.side_effect = [invalid, _event("F1")]
    events: list[StoryEvent] = []
    visual_story._analyse(server, Event(), _group(), events)
    original, corrected = server.chat.call_args_list
    assert original.args[0]["messages"][1] == corrected.args[0]["messages"][1]
    assert "Исправь ответ" in corrected.args[0]["messages"][0]["content"]
    assert events[0]["frames"] == [{"frameId": "f23", "timeMs": 920}]


def test_cancel_before_retry() -> None:
    stop = Event()
    server = Mock()

    def cancel(_: object) -> dict[str, object]:
        stop.set()
        return _event("F9")

    server.chat.side_effect = cancel
    with pytest.raises(Cancelled):
        visual_story._analyse(server, stop, _group(), [])
    server.chat.assert_called_once()


# @verifies REQ-GEN-005
def test_split_before_context_overflow_preserves_frame_and_speech_pairing() -> None:
    server = Mock()
    server.chat.side_effect = [_event("S1"), _event("S1")]
    group = StoryBatch(
        (StoryFrame("f123", 100, b"one"), StoryFrame("f456", 300, b"two")),
        tuple(
            Segment(segmentId=f"long{i}", startMs=i, endMs=i + 2, text="я" * 2400)
            for i in [100, 199]
        ),
        0,
        400,
    )
    events: list[StoryEvent] = []
    visual_story._analyse(server, Event(), group, events)
    assert [e["segmentIds"] for e in events] == [["long100"], ["long199"]]
    for request, expected in zip(
        server.chat.call_args_list, ["b25l", "dHdv"], strict=True
    ):
        _, _, picture = request.args[0]["messages"][1]["content"]
        assert picture["image_url"]["url"].endswith("," + expected)
    group.segments[0]["text"] *= 4
    with pytest.raises(ContextOverflow):
        visual_story._analyse(server, Event(), group, [])
    assert server.chat.call_count == 2


# @verifies REQ-GEN-004
# @verifies REQ-GEN-016
def test_no_events_does_not_invent_a_script() -> None:
    source = Transcript(
        transcriptId="t",
        title="Тест",
        bundleId="test",
        revision="1",
        streamIndex=0,
        segments=[],
    )
    progress = Mock()
    groups = [_group() for _ in range(300)]
    with (
        patch.object(
            visual_story, "story_batches", return_value=nullcontext((300, iter(groups)))
        ),
        patch.object(visual_story, "Server") as server,
    ):
        chat = server.return_value.__enter__.return_value.chat
        chat.return_value = _reply('{"events":[]}')
        result = visual_story.generate_visual_story(Mock(), source, Event(), progress)
    server.assert_called_once()
    assert chat.call_count == 300
    assert result["mode"] == "multimodal" and result["transcriptId"] == "t"
    assert not result["lines"] and not result["events"]
    progress.assert_called_with(600, 600)


def test_invalid_script_reference_never_published() -> None:
    source = Transcript(
        transcriptId="t",
        title="Тест",
        bundleId="test",
        revision="1",
        streamIndex=0,
        segments=[],
    )
    with (
        patch.object(
            visual_story,
            "story_batches",
            return_value=nullcontext((1, iter([_group()]))),
        ),
        patch.object(visual_story, "Server") as server,
        pytest.raises(ServerError, match="неизвестная ссылка"),
    ):
        chat = server.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _event("F1"),
            _reply('{"lines":[{"text":"Он вошёл.","eventIds":["e2"]}]}'),
        ]
        visual_story.generate_visual_story(Mock(), source, Event(), Mock())
    server.return_value.__exit__.assert_called_once()
