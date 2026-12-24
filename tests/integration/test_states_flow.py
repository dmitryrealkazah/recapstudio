import json
from threading import Event
from unittest.mock import patch

import pytest

from backend.contracts.generation import Dialogue, StoryEvent
from backend.generation.dialogue import _Budget, _Stages
from backend.generation.scenes import Scene
from backend.generation.states import History, trace_states
from backend.inference import local_api
from backend.inference.local_api import Target
from backend.inference.server import Server


# @verifies REQ-PLT-003
# @verifies REQ-LLM-002
@pytest.mark.parametrize("context", [12288, 65536])
def test_history_through_external_stage(context: int) -> None:
    names = ["Ира", "Борис", "Вера", "Глеб", "Даша", "Егор"]
    scenes: list[Scene] = []
    story = Dialogue(dialogueId="d", transcriptId="t", events=[], lines=[])
    endings = {
        1: "По следам Ира подозревает Бориса в краже. Она ищет его только потому, что обещана награда.",
        7: "Даша потеряла пропуск.",
        8: "Ира и Вера обсуждают Дашу. В разговоре звучит: «Она потеряла пропуск».",
        9: "Вера возвращает Даше её пропуск.",
        14: "Ира продолжает поиск Бориса уже ради спасения друга.",
        27: "Ира называет настоящего вора до получения письма.",
        28: "Эпилог: из письма Ира узнаёт, что Борис невиновен, и мирится с ним.",
    }
    for i in range(1, 29):
        event = StoryEvent(
            eventId=f"e{i}",
            segmentIds=[],
            text="Скрытая запись",
            characters=[{"id": f"face{i}", "name": names[i % 6] if i % 7 else ""}],
        )
        story["events"].append(event)
        scenes.append(
            Scene(
                title="Вера признаётся в потере пропуска" if i == 8 else f"Поиск {i}",
                summary="Снег. " * 90 + endings.get(i, ""),
                importance="medium",
                blocks=[{"text": event["text"], "eventIds": [event["eventId"]]}],
            )
        )
    expected = History(
        name="Ира",
        changes=[
            {"scene": 1, "kind": "belief", "text": "Подозревает Бориса."},
            {"scene": 1, "kind": "plan", "text": "Найти Бориса."},
            {"scene": 1, "kind": "motive", "text": "Ищет ради награды."},
            {"scene": 14, "kind": "motive", "text": "Теперь ищет ради спасения друга."},
            {"scene": 28, "kind": "knowledge", "text": "Узнаёт о невиновности Бориса."},
            {"scene": 28, "kind": "fact", "text": "Мирится с Борисом."},
        ],
        warnings=[
            {"sceneIds": [27, 28], "text": "Откуда Ира знала имя вора до письма?"}
        ],
    )
    ambiguous = History(
        name="Вера",
        changes=[{"scene": 9, "kind": "fact", "text": "Возвращает Даше пропуск."}],
        warnings=[
            {
                "sceneIds": [7, 8, 9],
                "text": "Заголовок приписывает Вере потерю пропуска Даши.",
            }
        ],
    )
    budget = _Budget(
        Target(
            baseUrl="http://localhost:9000/v1",
            model="qwen4",
            context=context,
            reasoning="low",
        )
    )
    stop = Event()
    reply = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({"histories": [expected, ambiguous]})
                },
            }
        ]
    }
    with (
        patch.object(
            local_api, "_exchange", side_effect=[{"data": [{"id": "qwen4"}]}, {}, reply]
        ) as exchange,
        _Stages(stop, Server) as stages,
    ):
        result = trace_states(scenes, story, stages.use(budget), budget, stop)
    assert result == [expected, ambiguous]
    assert exchange.call_count == 3
    for call in exchange.call_args_list[1:]:
        body = call.args[3]
        assert body["model"] == "qwen4" and body["reasoning_effort"] == "low"
        assert body["max_tokens"] == budget.reply
        schema = body["response_format"]["json_schema"]
        assert schema["name"] == "states"
        system, user = [m["content"] for m in body["messages"]]
        assert "смену мотива" in system and "не определяют говорящего" in system
        instructions = " ".join(system.split())
        assert "motive — только подтверждённая причина поступка" in instructions
        assert (
            "почему герой принял решение или поступил так, выдели причину отдельно как motive"
            in instructions
        )
        assert (
            "по косвенной улике до подтверждения — belief, не fact и не knowledge"
            in instructions
        )
        assert "Проверяй заголовок по описанию" in instructions
        assert "сверяй роли разных героев в соседних сценах" in instructions
        assert "При неясном местоимении не приписывай реплику" in instructions
        assert (
            "Противоречия заголовка, описания и соседних сцен вынеси в warnings"
            in instructions
        )
        assert "motive" in json.dumps(schema)
        assert (
            len((system + user + json.dumps(body["response_format"])).encode()) + 512
            <= budget.available
        )
        data = json.loads(user)
        assert set(data["names"]) == set(names) and len(data["names"]) == 6
        assert "face" not in user and "Скрытая запись" not in user
        rows = data["scenes"]
        assert [row[0] for row in rows] == list(range(1, 29))
        assert rows[-1][-1].endswith("мирится с ним.")
        if context == 65536:
            assert [row[-2:] for row in rows] == [
                [s["title"], s["summary"]] for s in scenes
            ]
        else:
            assert "…" in user
