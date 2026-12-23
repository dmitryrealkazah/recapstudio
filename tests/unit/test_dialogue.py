import json
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Segment, Transcript
from backend.generation.dialogue import _PROFILE, _batch, _parse, generate_dialogue
from backend.inference.server import Cancelled, ContextOverflow, ServerError


def transcript(*texts: str) -> Transcript:
    return Transcript(
        transcriptId="t",
        title="Тест",
        bundleId="test",
        revision="1",
        streamIndex=1,
        segments=[
            Segment(
                segmentId=f"s{i}", startMs=i * 1000, endMs=i * 1000 + 500, text=text
            )
            for i, text in enumerate(texts, 1)
        ],
    )


def response(content: str, reason: str = "stop") -> dict[str, object]:
    return {"choices": [{"finish_reason": reason, "message": {"content": content}}]}


# @verifies REQ-GEN-010
def test_script_continues_in_same_style_without_reusing_previous_evidence() -> None:
    server = Mock()
    server.chat.return_value = response(
        '{"lines":[{"eventIds":["e2"],"text":"Затем она уходит."}]}'
    )
    previous = {"text": "Она закрывает дверь."}
    _batch(
        server,
        Event(),
        [("e1", "Закрыла дверь."), ("e2", "Ушла.")],
        1,
        previous,
        script=True,
    )
    body = server.chat.call_args.args[0]
    instruction, data = body["messages"]
    assert "нейтральный рассказ для чтения вслух" in instruction["content"]
    assert "Пиши по-русски" in instruction["content"]
    payload, suffix = data["content"].split("\n\n")
    assert "Начни с e2, закончи e2." in suffix
    assert json.loads(payload) == {
        "previous": previous,
        "items": {"e2": "Ушла."},
    }


def test_context_budget_includes_suffix() -> None:
    server = Mock()
    server.chat.return_value = response(
        '{"events":[{"text":"Начало.","segmentIds":["s1"]}]}'
    )
    _batch(server, Event(), [("s1", "x")], 0, None, script=False)
    messages = server.chat.call_args.args[0]["messages"]
    used = sum(len(m["content"].encode()) for m in messages)
    remaining = _PROFILE.context_tokens - _PROFILE.reply_tokens - 256 - used
    exact = "x" * (remaining + 1)
    _batch(server, Event(), [("s1", exact)], 0, None, script=False)
    with pytest.raises(ContextOverflow, match="s1"):
        _batch(server, Event(), [("s1", exact + "x")], 0, None, script=False)
    assert server.chat.call_count == 2


# @verifies REQ-GEN-011
@pytest.mark.parametrize(
    "reply",
    [
        {},
        {"choices": []},
        response("{"),
        response('{"lines":[],"lines":[{"eventIds":["e4"],"text":"Текст"}]}'),
        response('{"lines":[]}'),
        response('{"lines":[{"eventIds":[],"text":"Текст"}]}'),
        response('{"lines":[{"eventIds":["e4"],"text":" "}]}'),
        response('{"lines":[{"eventIds":["e4"],"text":"Текст","startMs":5}]}'),
        response('{"lines":[{"eventIds":["e4"],"text":"Текст"}]}', "length"),
        response('{"lines":[{"eventIds":["e1","e4"],"text":"Из другой части"}]}'),
        response('{"lines":[{"eventIds":["e3"],"text":"Без конца"}]}'),
        response('{"lines":[{"eventIds":["e4","e4"],"text":"Повтор"}]}'),
        response(
            '{"lines":[{"eventIds":["e3"],"text":"Раз"},{"eventIds":["e2","e4"],"text":"Два"}]}'
        ),
    ],
)
def test_invalid_reply(reply: dict[str, object]) -> None:
    with pytest.raises(ServerError):
        _parse(reply, "lines", "eventIds", ["e2", "e3", "e4"])


@pytest.mark.parametrize("texts", [(), ("  ",)])
def test_no_speech(texts: tuple[str, ...]) -> None:
    with (
        patch("backend.generation.dialogue.Server") as server,
        pytest.raises(ValueError, match="речью"),
    ):
        generate_dialogue(transcript(*texts), Event(), Mock())
    server.assert_not_called()


def test_unsplittable_input() -> None:
    with (
        patch("backend.generation.dialogue.Server") as server,
        pytest.raises(ContextOverflow, match="s1"),
    ):
        generate_dialogue(transcript("я" * 10000), Event(), Mock())
    server.return_value.__enter__.return_value.chat.assert_not_called()
    server.return_value.__exit__.assert_called_once()


def test_stop_after_events() -> None:
    stop = Event()
    with (
        patch("backend.generation.dialogue.Server") as server,
        pytest.raises(Cancelled),
    ):
        chat = server.return_value.__enter__.return_value.chat
        chat.return_value = response(
            '{"events":[{"segmentIds":["s1"],"text":"Приветствие."}]}'
        )
        generate_dialogue(transcript("Привет!"), stop, lambda *_: stop.set())
    chat.assert_called_once()
    server.return_value.__exit__.assert_called_once()


# @verifies REQ-GEN-005
def test_long_previous_speech_does_not_displace_next_segment() -> None:
    text = "я" * 2500
    with patch("backend.generation.dialogue.Server") as server:
        chat = server.return_value.__enter__.return_value.chat
        chat.side_effect = [
            response('{"events":[{"segmentIds":["s1"],"text":"Начало."}]}'),
            response('{"events":[{"segmentIds":["s1","s2"],"text":"Развязка."}]}'),
            response('{"lines":[{"eventIds":["e1"],"text":"История завершается."}]}'),
        ]
        result = generate_dialogue(transcript(text, text), Event(), Mock())
    first, second, script = [
        json.loads(call.args[0]["messages"][1]["content"].split("\n\n")[0])
        for call in chat.call_args_list
    ]
    assert first["items"] == {"s1": text}
    assert second["previous"] == {"segmentId": "s1", "text": "Начало."}
    assert second["items"] == {"s2": text}
    assert script["items"] == {"e1": "Развязка."}
    assert result["events"][0]["segmentIds"] == ["s1", "s2"]
    assert result["lines"] == [{"eventIds": ["e1"], "text": "История завершается."}]


# @verifies REQ-GEN-005
@pytest.mark.parametrize("bad_ref", ["s1", "s4"])
def test_byte_budget_and_references_are_local(bad_ref: str) -> None:
    with (
        patch("backend.generation.dialogue.Server") as server,
        pytest.raises(ServerError, match="events"),
    ):
        chat = server.return_value.__enter__.return_value.chat
        chat.side_effect = [
            response('{"events":[{"segmentIds":["s1","s2"],"text":"Начало."}]}'),
            response(
                json.dumps(
                    {"events": [{"segmentIds": [bad_ref, "s3"], "text": "Конец."}]}
                )
            ),
        ]
        generate_dialogue(transcript(*(["я" * 1600] * 3)), Event(), Mock())
    assert [
        list(
            json.loads(call.args[0]["messages"][1]["content"].split("\n\n")[0])["items"]
        )
        for call in chat.call_args_list
    ] == [["s1", "s2"], ["s3"]]
    server.return_value.__exit__.assert_called_once()
