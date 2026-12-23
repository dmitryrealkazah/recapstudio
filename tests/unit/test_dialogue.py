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


def test_retry_halves_fitted_input_not_nominal_limit() -> None:
    server = Mock()
    server.chat.side_effect = [
        response('{"events":[{"segmentIds":["s1","s1"],"text":"Повтор."}]}'),
        response('{"events":[{"segmentIds":["s1"],"text":"Начало."}]}'),
    ]
    source = [(f"s{i}", "я" * 1600) for i in range(1, 25)]
    end, rows = _batch(server, Event(), source, 0, None, script=False)
    assert (end, rows) == (1, [(["s1"], "Начало.")])
    assert [
        list(json.loads(c.args[0]["messages"][1]["content"].split("\n\n")[0])["items"])
        for c in server.chat.call_args_list
    ] == [["s1", "s2"], ["s1"]]


@pytest.mark.parametrize("script", [False, True])
def test_retry_limit_returns_exact_server_error(script: bool) -> None:
    server = Mock()
    server.chat.return_value = response("{", "length")
    prefix = "e" if script else "s"
    source = [(f"{prefix}{i}", "Фраза") for i in range(1, 27)]
    previous = {"text": "Ранее."} if script else {"segmentId": "s1", "text": "Ранее."}
    with pytest.raises(ServerError, match="исчерпан резерв") as caught:
        _batch(server, Event(), source, 1, previous, script=script)
    assert type(caught.value) is ServerError
    assert str(caught.value).startswith("Пересказ:")
    assert ("e2–e2" if script else "s1–s2") in str(caught.value)
    inputs = [
        json.loads(c.args[0]["messages"][1]["content"].split("\n\n")[0])
        for c in server.chat.call_args_list
    ]
    assert [len(data["items"]) for data in inputs] == [24, 12, 6, 3, 1]
    assert all(data["previous"] == previous for data in inputs)


@pytest.mark.parametrize(
    "failure",
    [
        response('{"events":[{"segmentIds":["s2","s1","s3"],"text":"Чужой ID."}]}'),
        response('{"events":[{"segmentIds":["s2","s1"],"text":"Возврат."},{}]}'),
        response('{"events":[{"segmentIds":[],"text":"Пусто."}]}'),
        response("{"),
        response("", "other"),
        ServerError("Пересказ: ответ Qwen оборван, исчерпан резерв токенов."),
        Cancelled("Остановка."),
    ],
)
def test_non_retryable_error_stops_before_progress(failure: object) -> None:
    progress = Mock()
    with (
        patch("backend.generation.dialogue.Server") as server,
        pytest.raises(ServerError),
    ):
        chat = server.return_value.__enter__.return_value.chat
        chat.side_effect = [failure]
        generate_dialogue(transcript("Раз", "Два"), Event(), progress)
    chat.assert_called_once()
    progress.assert_not_called()
    server.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("cancel_at", [1, 2])
def test_stop_during_truncated_reply_prevents_retry(cancel_at: int) -> None:
    stop = Event()
    progress = Mock()

    def cancel(_: object) -> dict[str, object]:
        if chat.call_count == cancel_at:
            stop.set()
        return response("{", "length")

    with (
        patch("backend.generation.dialogue.Server") as server,
        pytest.raises(Cancelled),
    ):
        chat = server.return_value.__enter__.return_value.chat
        chat.side_effect = cancel
        generate_dialogue(transcript("Раз", "Два", "Три", "Четыре"), stop, progress)
    assert chat.call_count == cancel_at
    progress.assert_not_called()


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


# @verifies REQ-GEN-011
@pytest.mark.parametrize(
    ("name", "field", "prefix"),
    [("events", "segmentIds", "s"), ("lines", "eventIds", "e")],
)
def test_shared_boundary_is_kept_for_both_records(
    name: str, field: str, prefix: str
) -> None:
    ids = [f"{prefix}{i}" for i in (9, 10, 11)]
    rows = [(ids[:2], "Нашли ключ."), (ids[1:], "Открыли дверь.")]
    data = {name: [{field: refs, "text": text} for refs, text in rows]}
    assert _parse(response(json.dumps(data)), name, field, ids) == rows


@pytest.mark.parametrize(
    ("refs", "message"),
    [
        (["s11", "s11", "s12"], "повтор ссылки s11"),
        (["s10", "s12"], "возврат от s11 к s10"),
        (["s11", "s10", "s12"], "возврат от s11 к s10"),
        (["s11", "Секретная фраза", "s12"], "неизвестная ссылка №2 после s11"),
        ([], "пустой список ссылок"),
        (["s11"], "нет ссылки на конец части s12"),
        ("s12", "неверная структура ответа"),
    ],
)
def test_diagnostics_do_not_echo_model_text(refs: object, message: str) -> None:
    data = {
        "events": [
            {"segmentIds": ["s10", "s11"], "text": "Начало."},
            {"segmentIds": refs, "text": "Секретная фраза"},
        ]
    }
    with pytest.raises(ServerError) as caught:
        _parse(
            response(json.dumps(data)), "events", "segmentIds", ["s10", "s11", "s12"]
        )
    error = str(caught.value)
    assert type(caught.value) is ServerError
    assert error.startswith("Пересказ: хронология (events), часть s10–s12")
    assert message in error
    assert "Секретная фраза" not in error


@pytest.mark.parametrize("second", [["e2"], ["e2", "e3"]])
def test_shared_reference_does_not_allow_duplicate_record(second: list[str]) -> None:
    data = {
        "lines": [
            {"eventIds": ["e2"], "text": "Она ушла."},
            {"eventIds": second, "text": " Она ушла. "},
        ]
    }
    with pytest.raises(ServerError, match="сценарий .*повтор записи на e2"):
        _parse(response(json.dumps(data)), "lines", "eventIds", second)


def test_same_event_cannot_reappear_on_shared_segment() -> None:
    data = {
        "events": [
            {"segmentIds": ["s1"], "text": text}
            for text in ("Нашла ключ.", "Открыла дверь.", "Нашла ключ.")
        ]
    }
    with pytest.raises(ServerError, match="запись 3: повтор записи на s1"):
        _parse(response(json.dumps(data)), "events", "segmentIds", ["s1"])


@pytest.mark.parametrize("script", [False, True])
def test_third_record_on_same_boundary_requires_smaller_batch(script: bool) -> None:
    prefix, name, field = (
        ("e", "lines", "eventIds") if script else ("s", "events", "segmentIds")
    )
    ids = [f"{prefix}{i}" for i in range(1, 4)]
    data = {
        name: [
            {field: ids[:2], "text": "Первая."},
            {field: ids[1:2], "text": "Вторая."},
            {field: ids[1:], "text": "Третья."},
        ]
    }
    invalid = response(json.dumps(data))
    with pytest.raises(
        ServerError, match=f"запись 3: ссылка {ids[1]} уже у двух записей"
    ):
        _parse(invalid, name, field, ids)
    server = Mock()
    server.chat.side_effect = [
        invalid,
        response(json.dumps({name: [{field: ids[:1], "text": "Итог."}]})),
    ]
    assert _batch(
        server, Event(), [(key, "Факт.") for key in ids], 0, None, script=script
    ) == (1, [(ids[:1], "Итог.")])
    assert server.chat.call_count == 2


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
