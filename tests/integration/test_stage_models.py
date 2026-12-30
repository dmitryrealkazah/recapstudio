import json
from contextlib import nullcontext
from threading import Event
from unittest.mock import MagicMock, Mock, patch

import pytest

from backend.generation import dialogue, scenes, visual_story
from backend.generation.story_frames import StoryBatch
from backend.inference.local_api import StructuredOutputError, Target
from backend.inference.server import Cancelled, ContextOverflow, ServerError
from tests.integration.test_dialogue_flow import answer, speech
from tests.integration.test_scenes_flow import _CARD, _reply, _sources
from tests.unit.test_character_story import _frame

_MODEL = Target(
    baseUrl="http://localhost:9000/v1", model="test", context=32768, reasoning="low"
)
_LINE = answer(lines=[{"text": "Анна вошла.", "eventIds": ["e1"]}])


# @verifies REQ-LLM-002
@pytest.mark.parametrize("invalid", [answer(events=None), StructuredOutputError()])
def test_external_events_then_builtin_draft(invalid: object) -> None:
    external, builtin = MagicMock(), MagicMock()
    chat = external.__enter__.return_value.chat
    chat.side_effect = [
        invalid,
        answer(events=[{"text": "Анна вошла.", "segmentIds": ["s1"]}]),
    ]
    builtin.__enter__.return_value.chat.return_value = _LINE

    def open_stage(
        target: Target | None, *args: object, reply_tokens: int
    ) -> MagicMock:
        if target is not None:
            assert target == _MODEL and reply_tokens == 4096
            return external
        external.__exit__.assert_called_once()
        assert reply_tokens == 2048
        return builtin

    with patch.object(dialogue, "connect", side_effect=open_stage):
        story = dialogue.generate_dialogue(
            speech("Анна вошла."), Event(), Mock(), models={"events": _MODEL}
        )
    assert story["events"][0]["segmentIds"] == ["s1"]
    assert story["lines"][0]["eventIds"] == ["e1"]
    assert chat.call_count == 2
    request = chat.call_args.args[0]
    schema = request["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["events"]["items"]["properties"]["segmentIds"]["items"][
        "enum"
    ] == ["s1"]
    assert (
        builtin.__enter__.return_value.chat.call_args.args[0]["response_format"][
            "json_schema"
        ]["name"]
        == "lines"
    )
    builtin.__exit__.assert_called_once()


# @verifies REQ-LLM-002
@pytest.mark.parametrize("shortened", [True, False])
def test_large_external_event_retried_before_builtin_draft(shortened: bool) -> None:
    model = _MODEL.copy()
    model["context"] = 65536
    external, builtin = MagicMock(), MagicMock()
    chat = external.__enter__.return_value.chat
    long = answer(events=[{"text": "Я" * 6000, "segmentIds": ["s1"]}])
    short = answer(events=[{"text": "Анна вошла.", "segmentIds": ["s1"]}])
    chat.side_effect = [long, short if shortened else long]
    builtin.__enter__.return_value.chat.return_value = _LINE
    progress = Mock()
    with patch.object(dialogue, "connect", side_effect=[external, builtin]) as connect:
        if shortened:
            result = dialogue.generate_dialogue(
                speech("Вошла."), Event(), progress, models={"events": model}
            )
            assert result["events"] == [
                {"text": "Анна вошла.", "segmentIds": ["s1"], "eventId": "e1"}
            ]
            assert result["lines"][0]["eventIds"] == ["e1"]
            assert [c.args[0] for c in connect.call_args_list] == [model, None]
            assert progress.call_count == 2
        else:
            with pytest.raises(ContextOverflow, match="черновика"):
                dialogue.generate_dialogue(
                    speech("Вошла."), Event(), progress, models={"events": model}
                )
            connect.assert_called_once()
            progress.assert_not_called()
    initial, retry = [c.args[0]["messages"] for c in chat.call_args_list]
    assert "Сократи" in retry[0]["content"] and initial[1] == retry[1]


# @verifies REQ-LLM-002
def test_large_draft_accepts_same_event_without_retry() -> None:
    model = _MODEL.copy()
    model["context"] = 65536
    text = "Я" * 6000
    with patch.object(dialogue, "connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            answer(events=[{"text": text, "segmentIds": ["s1"]}]),
            _LINE,
        ]
        result = dialogue.generate_dialogue(
            speech("Вошла."), Event(), Mock(), models={"events": model, "draft": model}
        )
    connect.assert_called_once()
    assert chat.call_count == 2 and result["events"][0]["text"] == text


# @verifies REQ-LLM-002
def test_cancel_before_switch_and_no_foreign_ids() -> None:
    stop = Event()
    with patch.object(dialogue, "connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = answer(events=[{"text": "Вышел.", "segmentIds": ["s2"]}])
        with pytest.raises(ServerError, match="неизвестная ссылка"):
            dialogue.generate_dialogue(
                speech("Текст"), stop, Mock(), models={"events": _MODEL}
            )
        chat.assert_called_once()
        chat.return_value = answer(events=[{"text": "Вышел.", "segmentIds": ["s1"]}])
        with pytest.raises(Cancelled):
            dialogue.generate_dialogue(
                speech("Текст"), stop, lambda *_: stop.set(), models={"draft": _MODEL}
            )
        assert [c.args[0] for c in connect.call_args_list] == [_MODEL, None]
        assert connect.return_value.__exit__.call_count == 2


# @verifies REQ-LLM-003
# @verifies REQ-CAST-006
def test_repeat_with_same_faces_and_eight_images() -> None:
    source = speech("Слова " * 900)
    batch = StoryBatch(
        tuple(_frame(i) for i in range(1, 9)), tuple(source["segments"]), 0, 1000
    )
    face = {"id": "P001", "name": "Анна", "box": [0.2, 0.2, 0.3, 0.3]}
    results = []
    for model in (_MODEL, Target(**{**_MODEL, "context": 65536})):
        with (
            patch.object(
                visual_story,
                "story_batches",
                return_value=nullcontext((1, iter([batch]))),
            ),
            patch.object(dialogue, "connect") as connect,
        ):
            chat = connect.return_value.__enter__.return_value.chat
            chat.side_effect = [
                answer(
                    events=[{"text": "Анна вошла.", "sourceIds": ["F1"], "roles": []}]
                ),
                answer(
                    events=[{"text": "Анна вошла.", "sourceIds": ["F8"], "roles": []}]
                ),
                _LINE,
            ]
            result = visual_story.generate_visual_story(
                Mock(),
                source,
                Event(),
                Mock(),
                ("cast", {8: [face]}),
                models={"events": model, "draft": model.copy()},
            )
            connect.assert_called_once()
            assert connect.call_args.args[0] == model
            initial, correction, _ = chat.call_args_list
            parts = initial.args[0]["messages"][1]["content"]
            assert len([p for p in parts if p["type"] == "image_url"]) == 8
            assert json.loads(parts[0]["text"])["faces"]["F8"] == {"P001": "Анна"}
            assert "не подтверждают имя" in correction.args[0]["messages"][0]["content"]
            event = result["events"][0]
            assert event["frames"] == [{"frameId": "f8", "timeMs": 320}]
            assert event["characters"] == [{"id": "P001", "name": "Анна"}]
            results.append(result)
    assert results[0]["dialogueId"] != results[1]["dialogueId"]
    assert results[0]["events"] == results[1]["events"]


# @verifies REQ-CAST-006
# @verifies REQ-LLM-002
@pytest.mark.parametrize("mixed", [False, True])
def test_eight_frames_retry_then_split_with_inherited_name_check(mixed: bool) -> None:
    source = speech(*(["Слова."] * 8))
    frames = tuple(_frame(i) for i in range(1, 9))
    batch = StoryBatch(frames, tuple(source["segments"]), 0, 24000)
    face = {"id": "P001", "name": "Анна", "box": [0.2, 0.2, 0.3, 0.3]}
    invalid = answer(
        events=[
            {"text": "Вошла.", "sourceIds": ["F1", "F2", "F3", "F4", "F5"], "roles": []}
        ]
    )
    unsupported = answer(
        events=[{"text": "Анна вошла.", "sourceIds": ["F1"], "roles": []}]
    )
    with (
        patch.object(
            visual_story, "story_batches", return_value=nullcontext((1, iter([batch])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            invalid,
            unsupported if mixed else invalid,
            unsupported,
            answer(events=[]),
            answer(events=[{"text": "Анна вошла.", "sourceIds": ["F4"], "roles": []}]),
            _LINE,
        ]
        result = visual_story.generate_visual_story(
            Mock(),
            source,
            Event(),
            Mock(),
            ("cast", {8: [face]}),
            models={"events": _MODEL, "draft": _MODEL},
        )
    assert chat.call_count == 6
    queries = [call.args[0]["messages"] for call in chat.call_args_list[:-1]]
    first = queries[0][0]["content"]
    assert '["F1","S1"]' in first and "1–4" in first and "F8" in first and "S8" in first
    assert "Неверные ссылки" in queries[1][0]["content"]
    assert "не подтверждают имя" in queries[3][0]["content"]
    assert [len(q[1]["content"]) for q in queries] == [17, 17, 9, 9, 9]
    assert len(result["events"]) == 1
    assert result["events"][0]["frames"] == [{"frameId": "f8", "timeMs": 320}]


# @verifies REQ-LLM-002
@pytest.mark.parametrize("recover", [True, False])
def test_visual_schema_failure_and_foreign_frame(recover: bool) -> None:
    batch = StoryBatch((_frame(1), _frame(2)), (), 0, 100)
    invalid = answer(events=[{"text": "Вышел.", "sourceIds": ["F3"]}])
    with (
        patch.object(
            visual_story, "story_batches", return_value=nullcontext((1, iter([batch])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            StructuredOutputError(),
            invalid,
            answer(events=[]) if recover else invalid,
            answer(events=[]) if recover else StructuredOutputError(),
        ]
        if recover:
            result = visual_story.generate_visual_story(
                Mock(), speech(), Event(), Mock(), models={"events": _MODEL}
            )
            assert result["events"] == []
        else:
            with pytest.raises(ServerError, match="Сцена"):
                visual_story.generate_visual_story(
                    Mock(), speech(), Event(), Mock(), models={"events": _MODEL}
                )
        assert chat.call_count == 4
        assert all(
            c.args[0]["response_format"]["type"] == "json_schema"
            for c in chat.call_args_list
        )
        connect.assert_called_once()


# @verifies REQ-SCN-002
# @verifies REQ-LLM-003
def test_legacy_dialogue_mixed_analysis_retries_without_losing_events() -> None:
    source, transcript = _sources("dialogue", 2)
    del source["mode"]
    first, second = MagicMock(), MagicMock()
    first.__enter__.return_value.chat.side_effect = [
        _reply(False, {"end": 1, "text": "Просьба."}),
        _reply(False, {"end": 1, "text": "Просьба."}),
        _reply(False, {"end": 1, "text": "Повтор."}),
    ]
    second.__enter__.return_value.chat.side_effect = [
        StructuredOutputError(),
        _reply(False, {**_CARD, "end": 1}),
        _reply(False, {**_CARD, "end": 1}),
    ]
    with patch.object(dialogue, "connect", side_effect=[first, second]) as connect:
        result = scenes.generate_scenes(
            source, transcript, Event(), Mock(), models={"scenes": _MODEL}
        )
    assert [c.args[0] for c in connect.call_args_list] == [None, _MODEL]
    assert [block["eventIds"] for scene in result for block in scene["blocks"]] == [
        ["e0"],
        ["e1"],
    ]
    assert source["events"][0]["text"] == "Нужно закрыть дверь."


# @verifies REQ-LLM-002
# @verifies REQ-SCN-002
def test_external_group_recovers_gradually_after_rejected_batches() -> None:
    source, transcript = _sources("dialogue", 160)
    for i, event in enumerate(source["events"]):
        event["text"] = f"Действие {i}."
    model = _MODEL.copy()
    model["context"] = 65536
    sizes: list[int] = []
    scene_sizes: list[int] = []

    def chat(body: dialogue.Json) -> dialogue.Json:
        system, user = (m["content"] for m in body["messages"])
        data = json.loads(user)
        size = len(data["items"])
        if body["response_format"]["json_schema"]["name"] == "scenes":
            scene_sizes.append(size)
            assert "больше 4 разных записей" not in system
            return _reply(False, {**_CARD, "end": size})
        assert "больше 4 разных записей" in system and "При join=true" in system
        sizes.append(size)
        first = data["items"][0]["text"]
        if first == "Действие 0." and size > 5:
            return _reply(False, {"end": size, "text": "Всё сразу."})
        if first == "Действие 15." and size > 1:
            raise StructuredOutputError()
        return _reply(
            first == "Действие 5.",
            *({"end": i, "text": "Действие."} for i in range(1, size + 1)),
        )

    with patch.object(dialogue, "connect") as connect:
        connect.return_value.__enter__.return_value.chat.side_effect = chat
        result = scenes.generate_scenes(
            source,
            transcript,
            Event(),
            Mock(),
            models={"blocks": model, "scenes": model},
        )
    assert sizes[:13] == [80, 40, 20, 10, 5, 5, 5, 7, 3, 1, 1, 1, 2]
    assert max(sizes[12:]) > 5
    assert scene_sizes[0] == 96
    blocks = [block for scene in result for block in scene["blocks"]]
    assert blocks[4]["eventIds"] == ["e4", "e5"]
    assert [key for block in blocks for key in block["eventIds"]] == [
        event["eventId"] for event in source["events"]
    ]
