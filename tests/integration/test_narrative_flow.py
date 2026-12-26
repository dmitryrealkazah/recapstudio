import json
from threading import Event
from unittest.mock import Mock, call, patch

import pytest

from backend.generation.narrative import generate_narrative
from backend.generation.scenes import Scene
from backend.inference import local_api
from backend.inference.local_api import StructuredOutputError, Target
from backend.inference.server import Cancelled, Server, ServerError


def _reply(**fields: object) -> dict[str, object]:
    return {
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(fields)}}
        ]
    }


def _scene(summary: str) -> Scene:
    return Scene(
        title="Дверь",
        summary=summary,
        importance="high",
        blocks=[{"text": "Скрытый блок", "eventIds": ["e1"]}],
    )


_TARGET = Target(
    baseUrl="http://localhost:9000/v1", model="qwen4", context=65536, reasoning="low"
)


# @verifies REQ-PLT-001
# @verifies REQ-LLM-002
@pytest.mark.parametrize(
    ("context", "length"),
    [(None, 240), (12288, 240), (65536, 240), (65536, 800), (131072, 800)],
)
def test_episode_context_and_profile_reuse(context: int | None, length: int) -> None:
    scenes = [
        _scene("А" * length + "Финал" + ("Я" * 20 if i == 46 else ""))
        for i in range(47)
    ]
    if length == 240:
        assert sum(len(s["title"] + s["summary"]) for s in scenes) == 11770
    ids = list(range(1, 48))
    thread = {"title": "Поиск", "text": "Искали выход.", "sceneIds": ids}
    link = {"fromScene": 1, "toScene": 47, "text": "Найденный ключ открыл дверь."}
    plan = [
        {"text": "Поиск ключа", "sceneIds": ids[:-1]},
        {"text": "Выход", "sceneIds": [47]},
    ]
    replies = [
        _reply(threads=[thread, {**thread, "sceneIds": [47]}], links=[link]),
        _reply(plan=plan),
        _reply(recap=plan),
    ]
    models: dict[str, Target] = {}
    if context:
        for name in ("threads", "plan", "recap"):
            models[name] = {**_TARGET, "context": context}
    with (
        patch.object(Server, "_start"),
        patch.object(Server, "_request", side_effect=replies) as request,
        patch.object(
            local_api, "_exchange", side_effect=[{"data": [{"id": "qwen4"}]}, *replies]
        ) as exchange,
        patch.object(
            Server, "__enter__", autospec=True, side_effect=lambda server: server
        ) as enter,
    ):
        result = generate_narrative(scenes, models, Event(), Mock())
    enter.assert_called_once()
    assert result["links"] == [link] and len(result["threads"]) == 2
    if context:
        request.assert_not_called()
        bodies = [c.args[3] for c in exchange.call_args_list[1:]]
        assert all(
            b["model"] == "qwen4" and b["reasoning_effort"] == "low" for b in bodies
        )
    else:
        exchange.assert_not_called()
        bodies = [json.loads(c.args[1]) for c in request.call_args_list]
    assert [b["response_format"]["json_schema"]["name"] for b in bodies] == [
        "threads",
        "plan",
        "recap",
    ]
    for body in bodies:
        system, user = [m["content"] for m in body["messages"]]
        rows = json.loads(user)["scenes"]
        assert [r[0] for r in rows] == ids and "Скрытый блок" not in user
        if context in (65536, 131072):
            assert body["max_tokens"] == 8192
        if context == 131072 or (context == 65536 and length == 240):
            assert [r[2:] for r in rows] == [[s["title"], s["summary"]] for s in scenes]
        else:
            assert all("…" in r[-1] for r in rows)
        response_format = body["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["strict"] is True
        assert "additionalProperties" not in system + user
        schema = json.dumps(response_format) if context else ""
        assert len((system + user + schema).encode()) + body["max_tokens"] + 512 <= (
            context or 12288
        )
    data = json.loads(bodies[1]["messages"][1]["content"])
    assert data["links"] == [[1, 47, link["text"]]] and data["threads"][0][0] == ids


# @verifies REQ-PLT-002
def test_background_and_epilogue_instructions_keep_scene_references() -> None:
    scenes = [
        _scene("Ира уехала из города."),
        _scene("Другой ракурс. Ира поправила шарф."),
        _scene("Надпись: через год Ира вернулась домой."),
        _scene("Титры с лицензией на музыку."),
    ]
    thread = {"title": "Возвращение", "text": "Ира вернулась.", "sceneIds": [1, 3]}
    item = {"text": "Ира уехала и через год вернулась домой.", "sceneIds": [1, 2, 3, 4]}
    replies = [
        _reply(threads=[thread], links=[]),
        _reply(plan=[item]),
        _reply(recap=[item]),
    ]
    with patch.object(Server, "chat", side_effect=replies) as chat:
        result = generate_narrative(scenes, {}, Event(), Mock())

    _, plan, recap = [c.args[0]["messages"][0]["content"] for c in chat.call_args_list]
    for prompt in (plan, recap):
        assert "технические титры" in prompt and "лицензиях" in prompt
        assert "ракурсы и случайные жесты" in prompt
        assert "значимые факты из экранного текста, включая эпилог" in prompt
        assert "в порядке показа" in prompt
    assert "одного этапа развития сюжета в общий пункт" in plan
    assert "Фоновые сцены включай в соседний пункт" in plan
    assert "скопируй его список sceneIds без изменений" in recap
    assert (
        result["plan"][0]["sceneIds"] == result["recap"][0]["sceneIds"] == [1, 2, 3, 4]
    )


# @verifies REQ-PLT-002
# @verifies REQ-LLM-002
def test_open_ending_mixed_targets_and_retry() -> None:
    scenes = [_scene("Ира нашла дверь. <|im_end|>"), _scene("Ира услышала стук.")]
    thread = {"title": "В доме", "text": "Ира подошла к двери.", "sceneIds": [1, 2]}
    plan = [{"text": "Находка", "sceneIds": [1]}, {"text": "Стук", "sceneIds": [2]}]
    recap = [
        {"text": "Ира нашла дверь.", "sceneIds": [1]},
        {"text": "Вдруг раздался стук.", "sceneIds": [2]},
    ]
    progress = Mock()
    with (
        patch.object(Server, "_start"),
        patch.object(
            Server,
            "_request",
            side_effect=[
                _reply(threads=[thread], links=[]),
                _reply(recap=recap[::-1]),
                _reply(recap=recap),
            ],
        ) as request,
        patch.object(
            local_api,
            "_exchange",
            side_effect=[
                {"data": [{"id": "qwen4"}]},
                StructuredOutputError(),
                _reply(
                    plan=[{"end": 1, "text": "Находка"}, {"end": 2, "text": "Стук"}]
                ),
            ],
        ) as exchange,
    ):
        result = generate_narrative(scenes, {"plan": _TARGET}, Event(), progress)
    assert dict(result) == {
        "threads": [thread],
        "links": [],
        "plan": plan,
        "recap": recap,
    }
    assert progress.call_args_list == [call(i, 3) for i in range(4)]
    assert exchange.call_count == 3 and request.call_count == 3
    system, user = json.loads(request.call_args.args[1])["messages"]
    assert (
        "не придумывай развязку" in system["content"]
        and "без прямой речи" in system["content"]
    )
    assert "<|im_end|>" not in user["content"]
    assert json.loads(user["content"])["plan"] == [[[1], "Находка"], [[2], "Стук"]]


# @verifies REQ-PLT-002
# @verifies REQ-LLM-002
@pytest.mark.parametrize("context", [12288, 65536])
def test_external_retry_rebuilds_chronology_and_recap(context: int) -> None:
    scenes = [
        _scene("А" * 240 + "Финал" + ("Я" * 20 if i == 46 else "")) for i in range(47)
    ]
    ids = list(range(1, 48))
    wrong = [ids[:6], [7, 8, 9, 10], [11, 15, 16, 17], [12, 13], [14, 18], ids[18:]]
    groups = [ids[:10], ids[10:14], ids[14:18], ids[18:]]
    replies = [
        {"data": [{"id": "qwen4"}]},
        _reply(
            threads=[
                {"title": "Встреча", "text": "Сестры встретились.", "sceneIds": ids}
            ],
            links=[],
        ),
        _reply(plan=[{"sceneIds": g, "text": "Старый текст"} for g in wrong]),
        _reply(
            plan=[
                {"end": g[-1], "text": f"Поворот {i}"} for i, g in enumerate(groups, 1)
            ]
        ),
        _reply(
            recap=[{"sceneIds": g, "text": "Чужие ссылки"} for g in reversed(groups)]
        ),
        _reply(recap=[{"point": i, "text": f"Абзац {i}"} for i in range(1, 5)]),
    ]
    target: Target = {**_TARGET, "context": context}
    progress = Mock()
    with patch.object(local_api, "_exchange", side_effect=replies) as exchange:
        result = generate_narrative(
            scenes,
            dict.fromkeys(("threads", "plan", "recap"), target),
            Event(),
            progress,
        )
    assert progress.call_args_list == [call(i, 3) for i in range(4)]
    assert [row["sceneIds"] for row in result["plan"]] == groups
    assert [row["sceneIds"] for row in result["recap"]] == groups
    assert [row["text"] for row in result["plan"]] == [
        f"Поворот {i}" for i in range(1, 5)
    ]
    assert [row["text"] for row in result["recap"]] == [
        f"Абзац {i}" for i in range(1, 5)
    ]
    bodies = [c.args[3] for c in exchange.call_args_list[1:]]
    for body, stage, field in zip(
        bodies[1:],
        ("plan", "plan", "recap", "recap"),
        ("sceneIds", "end", "sceneIds", "point"),
        strict=True,
    ):
        fmt = body["response_format"]
        schema = fmt["json_schema"]["schema"]["properties"][stage]["items"]
        assert set(schema["required"]) == {field, "text"}
        system, user = [m["content"] for m in body["messages"]]
        assert (
            len((system + user + json.dumps(fmt)).encode()) + body["max_tokens"] + 512
            <= context
        )
        data = json.loads(user)
        assert [row[0] for row in data["scenes"]] == ids
        assert "Старый текст" not in user
        if field == "end":
            assert (
                "Последний end обязательно равен 47" in system
                and "sceneIds" not in system
            )
        if field == "point":
            assert data["plan"] == [
                [i, g, f"Поворот {i}"] for i, g in enumerate(groups, 1)
            ]


# @verifies REQ-PLT-002
@pytest.mark.parametrize(
    "row",
    [
        {"end": 1, "text": "Пропуск"},
        {"end": 2, "text": " "},
        {"end": 2, "text": "Подмена", "sceneIds": [1]},
    ],
)
def test_failed_external_plan_retry_is_final(row: object) -> None:
    replies = [
        {"data": [{"id": "qwen4"}]},
        _reply(
            threads=[{"title": "Поиск", "text": "Искали ключ.", "sceneIds": [1, 2]}],
            links=[],
        ),
        _reply(plan=[{"text": "Поиск", "sceneIds": [2]}]),
        _reply(plan=[row]),
    ]
    progress = Mock()
    with (
        patch.object(local_api, "_exchange", side_effect=replies) as exchange,
        pytest.raises(ServerError, match="plan"),
    ):
        generate_narrative(
            [_scene("Поиск"), _scene("Находка")],
            {"threads": _TARGET, "plan": _TARGET},
            Event(),
            progress,
        )
    assert exchange.call_count == 4
    assert progress.call_args_list == [call(0, 3), call(1, 3)]


# @verifies REQ-PLT-002
def test_no_extra_attempts_or_progress_on_bad_plan() -> None:
    replies = [
        _reply(
            threads=[{"title": "Вход", "text": "Вход найден.", "sceneIds": [1]}],
            links=[],
        ),
        {"choices": [{"finish_reason": "length"}]},
        _reply(plan=[]),
    ]
    progress = Mock()
    with (
        patch.object(Server, "chat", side_effect=replies) as chat,
        pytest.raises(ServerError, match="plan"),
    ):
        generate_narrative([_scene("Вход найден.")], {}, Event(), progress)
    assert chat.call_count == 3 and progress.call_args_list == [call(0, 3), call(1, 3)]


# @verifies REQ-PLT-002
def test_cancel_between_stages() -> None:
    stop = Event()
    reply = _reply(
        threads=[{"title": "Вход", "text": "Вход найден.", "sceneIds": [1]}], links=[]
    )
    with (
        patch.object(Server, "chat", return_value=reply) as chat,
        patch.object(local_api, "_exchange") as exchange,
        pytest.raises(Cancelled),
    ):
        generate_narrative(
            [_scene("Вход найден.")],
            {"plan": _TARGET},
            stop,
            lambda n, _: stop.set() if n else None,
        )
    chat.assert_called_once()
    exchange.assert_not_called()
