import json
from threading import Event
from unittest.mock import Mock

import pytest

from backend.generation.dialogue import Json, _batch, _Budget
from backend.generation.scenes import _group
from backend.inference.local_api import StructuredOutputError, Target
from backend.inference.server import ContextOverflow
from tests.integration.test_dialogue_flow import answer
from tests.integration.test_scenes_flow import _CARD, _reply


def _limits(context: int) -> _Budget:
    return _Budget(
        Target(
            baseUrl="http://localhost:9000/v1",
            model="test",
            context=context,
            reasoning="off",
        )
    )


# @verifies REQ-LLM-002
@pytest.mark.parametrize(
    ("context", "scale"), [(12288, 1), (32768, 2), (65536, 4), (131072, 8)]
)
@pytest.mark.parametrize("cards", [True, False])
def test_group_sizes_and_reserved_output(context: int, scale: int, cards: bool) -> None:
    limits = _limits(context)
    assert limits.reply == scale * 2048
    sizes = []

    def chat(body: Json) -> Json:
        assert body["response_format"]["type"] == "json_schema"
        system, user = (m["content"] for m in body["messages"])
        schema_size = len(json.dumps(body["response_format"]).encode())
        assert (
            len((system + user).encode()) + schema_size + 256 + limits.reply <= context
        )
        size = len(json.loads(user)["items"])
        sizes.append(size)
        fields = _CARD if cards else {"text": "Действие."}
        return _reply(False, *({**fields, "end": i} for i in range(1, size + 1)))

    server = Mock()
    server.chat.side_effect = chat
    items: list[Json] = [{"text": str(i), "speech": []} for i in range(200)]
    groups = _group(server, Event(), items, cards, Mock(), limits, limits)
    assert sizes[0] == (24 if cards else 20) * scale
    assert [g.end for g in groups] == list(range(1, len(items) + 1))


# @verifies REQ-LLM-002
@pytest.mark.parametrize("script", [False, True])
def test_long_input_fits_only_expanded_stage(script: bool) -> None:
    server = Mock()
    prefix = "e" if script else "s"
    source = [(f"{prefix}1", "т" * 8000)]
    with pytest.raises(ContextOverflow):
        _batch(server, Event(), source, 0, None, script=script, limits=_limits(12288))
    server.chat.assert_not_called()
    server.chat.return_value = (
        answer(lines=[{"text": "Текст.", "eventIds": ["e1"]}])
        if script
        else answer(events=[{"text": "Текст.", "segmentIds": ["s1"]}])
    )
    end, rows = _batch(
        server, Event(), source, 0, None, script=script, limits=_limits(32768)
    )
    assert end == 1 and rows == [([source[0][0]], "Текст.")]


# @verifies REQ-LLM-002
@pytest.mark.parametrize("context", [12288, 131072])
def test_exact_context_includes_schema_and_format_retry(context: int) -> None:
    limits = _limits(context)
    server = Mock()
    valid = answer(lines=[{"text": "Вышел.", "eventIds": ["e1"]}])

    def run(text: str) -> int:
        server.chat.reset_mock()
        server.chat.side_effect = [StructuredOutputError(), valid]
        _batch(server, Event(), [("e1", text)], 0, None, script=True, limits=limits)
        first, retry = [c.args[0] for c in server.chat.call_args_list]
        assert first["messages"][1] == retry["messages"][1]
        assert "Проверь ссылки" in retry["messages"][0]["content"]
        prompt = "".join(m["content"] for m in retry["messages"])
        return (
            len(prompt.encode())
            + len(json.dumps(retry["response_format"]).encode())
            + 256
            + limits.reply
        )

    exact = "x" * (context - run("x") + 1)
    assert run(exact) == context
    with pytest.raises(ContextOverflow):
        run(exact + "x")
    server.chat.assert_not_called()
