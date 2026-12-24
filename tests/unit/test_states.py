import json
from threading import Event
from unittest.mock import Mock

import pytest

from backend.contracts.generation import Dialogue
from backend.generation.dialogue import Json, _Budget
from backend.generation.scenes import Scene
from backend.generation.states import trace_states
from backend.inference.local_api import StructuredOutputError
from backend.inference.server import Cancelled, ContextOverflow, Server, ServerError

_STORY = Dialogue(dialogueId="d", transcriptId="t", events=[], lines=[])
_SCENE = Scene(title="Порт", summary="Сумерки.", importance="low", blocks=[])
_FACT = {"scene": 1, "kind": "fact", "text": "Матрос вернулся."}
_ROW = {"name": "Матрос", "changes": [_FACT], "warnings": []}


def _reply(rows: object) -> Json:
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": json.dumps({"histories": rows})},
            }
        ]
    }


# @verifies REQ-PLT-003
@pytest.mark.parametrize(
    "rows",
    [
        None,
        [_ROW, {**_ROW, "name": " матрос "}],
        [{**_ROW, "name": " "}],
        [{**_ROW, "speaker": True}],
        [{**_ROW, "warnings": {}}],
        [{**_ROW, "changes": [{**_FACT, "scene": 2}, _FACT]}],
        [{**_ROW, "changes": [{**_FACT, "scene": True}]}],
        [{**_ROW, "changes": [{**_FACT, "scene": 3}]}],
        [{**_ROW, "changes": [{**_FACT, "kind": "rumor"}]}],
        [{**_ROW, "changes": [{**_FACT, "text": "\n"}]}],
        [{**_ROW, "warnings": [{"sceneIds": [1], "text": " "}]}],
        *[
            [{**_ROW, "warnings": [{"sceneIds": ids, "text": "Смена роли."}]}]
            for ids in ([], [0], [3], [True], [1.0], [2, 1], [1, 1])
        ],
    ],
)
def test_invalid_history_never_published(rows: object) -> None:
    server = Mock(spec=Server)
    server.chat.return_value = _reply(rows)
    with pytest.raises(ServerError, match="формат"):
        trace_states([_SCENE] * 2, _STORY, server, _Budget(), Event())
    assert server.chat.call_count == 2


# @verifies REQ-PLT-003
@pytest.mark.parametrize(
    "first",
    [
        StructuredOutputError("Неполный JSON"),
        {
            "choices": [
                {"finish_reason": "length", "message": {"content": '{"histories":[]}'}}
            ]
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"histories":[],"histories":[]}'},
                }
            ]
        },
    ],
)
def test_retry_without_names_allows_empty_result(first: object) -> None:
    server = Mock(spec=Server)
    server.chat.side_effect = [first, _reply([])]
    assert trace_states([_SCENE], _STORY, server, _Budget(), Event()) == []
    assert server.chat.call_count == 2
    assert (
        json.loads(server.chat.call_args.args[0]["messages"][1]["content"])["names"]
        == []
    )


# @verifies REQ-LLM-002
def test_no_request_if_scene_numbers_alone_exceed_context() -> None:
    server = Mock(spec=Server)
    with pytest.raises(ContextOverflow, match="контекст модели истории персонажей"):
        trace_states([_SCENE] * 1000, _STORY, server, _Budget(), Event())
    server.chat.assert_not_called()


@pytest.mark.parametrize("before", [True, False])
def test_stop_prevents_call_or_retry(before: bool) -> None:
    stop = Event()
    if before:
        stop.set()

    def interrupt(body: Json) -> Json:
        stop.set()
        return {}

    server = Mock(spec=Server)
    server.chat.side_effect = interrupt
    with pytest.raises(Cancelled):
        trace_states([_SCENE], _STORY, server, _Budget(), stop)
    assert server.chat.call_count == (0 if before else 1)
