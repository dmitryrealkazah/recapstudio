import json
from contextlib import nullcontext
from itertools import permutations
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


def _eight_frames() -> StoryBatch:
    return StoryBatch(
        tuple(StoryFrame(f"f{i}", i * 1000, b"png") for i in range(8)), (), 0, 8000
    )


# @verifies REQ-GEN-011
@pytest.mark.parametrize(
    "rows",
    [
        [{"text": "Он вошёл.", "sourceIds": ["F1"]}] * 5,
        [{"text": "я" * 181, "sourceIds": ["F1"]}],
        [{"text": "Он вошёл.", "sourceIds": ["F1", "F2", "F3", "F4", "F5"]}],
        [
            {"text": "Он вошёл.", "sourceIds": ["F1"]},
            {"text": "Он вошёл.", "sourceIds": ["F9"]},
        ],
    ],
)
def test_invalid_rows_not_hidden_by_merging(rows: object) -> None:
    server = Mock()
    server.chat.return_value = _reply(json.dumps({"events": rows}))
    events: list[StoryEvent] = []
    with pytest.raises(ServerError):
        visual_story._analyse(server, Event(), _eight_frames(), events)
    assert server.chat.call_count == 2 and not events


# @verifies REQ-GEN-005
def test_exact_repetitions_keep_all_valid_sources_at_limits() -> None:
    server = Mock()
    group = _eight_frames()
    group.segments = (Segment(segmentId="s99", startMs=0, endMs=2000, text="Здесь!"),)
    text = "я" * 180
    server.chat.return_value = _reply(
        json.dumps(
            {
                "events": [
                    {"text": text, "sourceIds": ["F6", "F5", "F4", "S1"]},
                    {"text": "Он вошёл.", "sourceIds": ["F3"]},
                    {"text": text, "sourceIds": ["F4", "F2", "F1", "S1"]},
                    {"text": "Она вошла.", "sourceIds": ["F7"]},
                ]
            }
        )
    )
    events: list[StoryEvent] = []
    visual_story._analyse(server, Event(), group, events)
    assert [e["text"] for e in events] == [text, "Он вошёл.", "Она вошла."]
    assert events[0]["segmentIds"] == ["s99"]
    assert [f["frameId"] for f in events[0]["frames"]] == ["f0", "f1", "f3", "f4", "f5"]


# @verifies REQ-GEN-005
@pytest.mark.parametrize("speech", [[], ["S1"]])
def test_open_close_open_preserves_repeated_action(speech: list[str]) -> None:
    server = Mock()
    group = _eight_frames()
    group.segments = (Segment(segmentId="s99", startMs=0, endMs=5000, text="Пора."),)
    opened, closed = "Он открыл дверь.", "Он закрыл дверь."
    server.chat.return_value = _reply(
        json.dumps(
            {
                "events": [
                    {"text": opened, "sourceIds": ["F1", *speech]},
                    {"text": closed, "sourceIds": ["F3"]},
                    {"text": opened, "sourceIds": ["F5", *speech]},
                ]
            }
        )
    )
    events: list[StoryEvent] = []
    visual_story._analyse(server, Event(), group, events)
    assert [e["text"] for e in events] == [opened, closed, opened]
    assert [e["frames"][0]["frameId"] for e in events] == ["f0", "f2", "f4"]


# @verifies REQ-GEN-011
def test_only_speech_duplicates_share_a_segment_without_a_frame() -> None:
    text = "Кто-то сообщил об отъезде."
    reply = _reply(
        json.dumps(
            {
                "events": [
                    {"text": text, "sourceIds": refs}
                    for refs in (["S1"], ["S1", "S2"], ["S3"], ["S1", "F1"])
                ]
            }
        )
    )
    assert visual_story._read(reply, ["F1", "S1", "S2", "S3"]) == [
        (text, ["S1", "S2"]),
        (text, ["S3"]),
        (text, ["F1", "S1"]),
    ]


# @verifies REQ-GEN-005
@pytest.mark.parametrize("order", list(permutations(range(3))))
@pytest.mark.parametrize("prefix", ["F", "S"])
def test_bridge_merges_all_matching_sources(
    order: tuple[int, ...], prefix: str
) -> None:
    text = "Он открыл дверь."
    ids = [f"{prefix}1", f"{prefix}2"]
    sources = [ids[:1], ids[1:], ids]
    rows = [{"text": text, "sourceIds": sources[i]} for i in order]
    reply = _reply(json.dumps({"events": rows}))
    assert visual_story._read(reply, ids) == [(text, ids)]


def test_cancel_on_second_length_prevents_split() -> None:
    server = Mock()
    stop = Event()

    def truncate(_: object) -> dict[str, object]:
        if server.chat.call_count == 2:
            stop.set()
        return {"choices": [{"finish_reason": "length"}]}

    server.chat.side_effect = truncate
    with pytest.raises(Cancelled):
        visual_story._analyse(server, stop, _eight_frames(), [])
    assert server.chat.call_count == 2


def test_persistent_length_stops_at_one_frame() -> None:
    server = Mock()
    server.chat.return_value = {"choices": [{"finish_reason": "length"}]}
    with pytest.raises(ServerError, match="Ответ оборван"):
        visual_story._analyse(server, Event(), _eight_frames(), [])
    assert server.chat.call_count == 8  # две попытки на 8, 4, 2 и 1 кадр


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
