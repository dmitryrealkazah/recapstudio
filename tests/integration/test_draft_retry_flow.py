import json
from threading import Event
from unittest.mock import Mock

import pytest

from backend.generation import draft_claims
from backend.generation.dialogue import Json, _Budget
from backend.generation.narrative import PassageOverload, draft_passage, fits_passages
from backend.inference.server import ContextOverflow, ServerError
from tests.integration.test_fact_draft_flow import _request
from tests.integration.test_fact_review_flow import _reply

ORDER_HINT = "Расположи parts по порядку строк supports"


# @verifies REQ-GEN-011
# @verifies REQ-FACT-008
def test_pronoun_hint_survives_three_sentences_only_in_current_paragraph() -> None:
    options: dict[str, Json] = {
        f"action:v{i}": {
            "_at": i,
            "sourceId": f"action:v{i}",
            "segmentIds": [],
            "frameIds": [f"f{i}"],
            "status": {"kind": "visual", "actors": []},
        }
        for i in range(1, 4)
    }
    data: Json = {
        "memoryId": "memory-test",
        "selectedFactIds": [],
        "supports": [draft_claims.support(row) for row in options.values()],
        "plan": "Дверь открылась, он вошёл, и свет погас.",
        "previous": None,
    }

    def reply(*texts: str) -> Json:
        return _reply(
            {
                "parts": [
                    {"sourceId": key, "text": text}
                    for key, text in zip(options, texts, strict=True)
                ]
            }
        )

    pronoun = reply("Дверь открылась,", "он вошёл,", "и свет погас.")
    three = reply("Дверь открылась.", "В прихожей послышались шаги.", "Свет погас.")
    fixed = reply("Дверь открылась,", "в прихожей послышались шаги,", "и свет погас.")
    server = Mock()
    next_paragraph = reply("Дверь закрылась,", "шаги стихли,", "и свет зажёгся.")
    server.chat.side_effect = [pronoun, three, fixed, three, next_paragraph]

    def run(limits: _Budget) -> Json:
        return draft_passage(server, Event(), "recap", limits, data, options)

    result = run(_Budget())
    assert server.chat.call_count == 3
    assert [draft_claims.support(c) for c in result["claims"]] == data["supports"]
    draft_claims.validate(result, options, None)
    bodies = [call.args[0] for call in server.chat.call_args_list]
    systems = [body["messages"][0]["content"] for body in bodies]
    assert all(_request(body) == ("recap", data) for body in bodies)
    hint = "Не начинай ни одну часть"
    assert [system.count(hint) for system in systems] == [0, 1, 1]
    assert ["Свяжи части запятыми" in system for system in systems] == [
        False,
        False,
        True,
    ]
    assert "отдельный sourceId" in " ".join(systems[2].split())
    assert "«Неизвестный»" in systems[2] and "без подлежащего" in systems[2]
    assert "Оставь только главное событие" not in systems[2]

    assert all(ORDER_HINT not in system for system in systems)
    data["plan"] = "Дверь закрылась."
    data["previous"] = result["text"]
    run(_Budget())
    assert server.chat.call_count == 5
    for call in server.chat.call_args_list[3:]:
        assert hint not in call.args[0]["messages"][0]["content"]


# @verifies REQ-FACT-008
# @verifies REQ-PLT-006
@pytest.mark.parametrize("first", ["order", "pronoun", "repeat", "form", "equal"])
def test_order_retry_preserves_supports_and_budget(first: str) -> None:
    options: dict[str, Json] = {
        "fact58": {
            "_at": 272240 if first == "equal" else 268400,
            "sourceId": "fact58",
            "segmentIds": ["s1"],
            "frameIds": [],
            "status": {"kind": "speech"},
        },
        "action:e102": {
            "_at": 272240,
            "sourceId": "action:e102",
            "segmentIds": [],
            "frameIds": ["f2"],
            "status": {"kind": "visual", "actors": []},
        },
    }
    data: Json = {
        "memoryId": "memory-test",
        "blockIds": [81, 82],
        "selectedFactIds": ["fact58"],
        "selectedActionIds": ["action:e102"],
        "supports": [draft_claims.support(row) for row in options.values()],
        "plan": "Стук и открытие двери.",
        "previous": None,
    }
    fact = {"sourceId": "fact58", "text": "Гость сообщил о стуке."}
    action = {"sourceId": "action:e102", "text": "Дверь открылась."}
    order = _reply({"parts": [action, fact]})
    pronoun = _reply({"parts": [fact, {**action, "text": "Он вошёл."}]})
    fixed = _reply({"parts": [fact, action]})
    form = _reply({"parts": [{**action, "text": "Дверь скрипнула. Вошли."}, fact]})
    server = Mock()
    server.chat.side_effect = {
        "order": [order, pronoun, fixed],
        "pronoun": [pronoun, order, fixed],
        "repeat": [order] * 3,
        "form": [form, pronoun, pronoun],
        "equal": [order],
    }[first]

    def run(limits: _Budget) -> Json:
        return draft_passage(server, Event(), "recap", limits, data, options)

    if first in ("repeat", "form"):
        with pytest.raises(ServerError) as failure:
            run(_Budget())
        assert not isinstance(failure.value, PassageOverload)
        if first == "repeat":
            assert isinstance(failure.value.__cause__, draft_claims.ClaimOrderError)
    else:
        result = run(_Budget())
        expected = [action, fact] if first == "equal" else [fact, action]
        assert [
            {"sourceId": c["sourceId"], "text": c["text"]} for c in result["claims"]
        ] == expected
        draft_claims.validate(result, options, None)

    bodies = [call.args[0] for call in server.chat.call_args_list]
    assert all(_request(body) == ("recap", data) for body in bodies)
    systems = [body["messages"][0]["content"] for body in bodies]
    assert all("Он вошёл." not in s and action["text"] not in s for s in systems)
    assert ORDER_HINT not in systems[0]
    if first == "equal":
        assert len(bodies) == 1
        return
    assert [s.count(ORDER_HINT) for s in systems] == [0, int(first != "pronoun"), 1]
    assert [s.count("Не начинай ни одну часть") for s in systems] == [
        0,
        int(first == "pronoun"),
        int(first != "repeat"),
    ]
    assert "Сохрани каждый sourceId вместе с его текстом" in systems[-1]
    tail = systems[-1].partition(ORDER_HINT)[2]
    assert "Если есть includeIds, сохрани их." in tail and "лишь" not in tail
    if first != "order":
        return

    # Резерв обеих подсказок нужен до первого запроса.
    last = bodies[-1]
    size = sum(len(m["content"].encode()) for m in last["messages"])
    size += len(json.dumps(last["response_format"]).encode()) + 512
    limits = Mock(target=None)
    limits.input_budget.return_value = size - 1
    with pytest.raises(ContextOverflow):
        run(limits)
    assert server.chat.call_count == 3
    limits.input_budget.return_value = size
    server.chat.side_effect = [order, pronoun, fixed]
    assert run(limits) == result
    assert [call.args[0] for call in server.chat.call_args_list[3:]] == bodies

    plan = data.copy()
    supports = plan.pop("supports")
    text = plan.pop("plan")
    stages: dict[str, _Budget] = {"plan": _Budget(), "recap": limits}
    # fits_passages резервирует до шести байт на символ будущего плана.
    limits.input_budget.return_value = size + 140 * 6 - len(text.encode()) - 1
    assert not fits_passages(plan, stages, None, supports)
    limits.input_budget.return_value += 1
    assert fits_passages(plan, stages, None, supports)


# @verifies REQ-FACT-008
# @verifies REQ-GEN-011
@pytest.mark.parametrize(
    "middle", ["fact59", "s59", "fact59\nТекст", "s５", "action:v2"]
)
def test_order_before_plan_only_on_retry(middle: str) -> None:
    options: dict[str, Json] = {
        "fact58": {
            "_at": 1,
            "sourceId": "fact58",
            "segmentIds": ["s1"],
            "frameIds": [],
            "status": {"kind": "speech", "roles": {"speaker": "Анна"}},
        },
        middle: {
            "_at": 2,
            "sourceId": middle,
            "segmentIds": ["s59"],
            "frameIds": [],
            "status": {"kind": "question" if middle == "s59" else "speech"},
        },
        "action:e102": {
            "_at": 3,
            "sourceId": "action:e102",
            "segmentIds": [],
            "frameIds": ["f2"],
            "status": {"kind": "visual", "actors": [{"characterId": "p2"}]},
        },
    }
    data: Json = {
        "memoryId": "memory-test",
        "selectedFactIds": ["fact58"] if middle == "s59" else ["fact58", middle],
        "selectedQuestionIds": [middle] if middle == "s59" else [],
        "selectedActionIds": ["action:e102"],
        "includeIds": ["fact58", "action:e102"],
        "supports": [draft_claims.support(row) for row in options.values()],
        "plan": "Борис открыл дверь, гость спросил об адресе, Анна сообщила о стуке.",
        "previous": None,
    }
    a = {"sourceId": "fact58", "text": "Анна сообщила о стуке."}
    b = {"sourceId": middle, "text": "Гость спросил об адресе."}
    c = {"sourceId": "action:e102", "text": "Борис открыл дверь."}
    fixed = _reply(
        {
            "parts": [
                a,
                {**b, "text": "Гость спросил об адресе,"},
                {**c, "text": "и Борис открыл дверь."},
            ]
        }
    )
    three = _reply({"parts": [a, b, c]})
    server = Mock()
    server.chat.side_effect = [_reply({"parts": [c, b, a]}), three, fixed, three, fixed]
    for _ in range(2):
        result = draft_passage(server, Event(), "recap", _Budget(), data, options)
        assert (
            result["text"]
            == "Анна сообщила о стуке. Гость спросил об адресе, и Борис открыл дверь."
        )
        for claim, source in zip(result["claims"], options.values(), strict=True):
            assert claim["status"] == source["status"]
            assert draft_claims.support(claim) == draft_claims.support(source)
            assert result["text"][claim["start"] : claim["end"]] == claim["text"]

    bodies = [call.args[0] for call in server.chat.call_args_list]
    assert all(_request(body) == ("recap", data) for body in bodies)
    systems = [body["messages"][0]["content"] for body in bodies]
    assert [s.count(ORDER_HINT) for s in systems] == [0, 1, 1, 0, 0]
    assert all("Борис" not in s and "Анна" not in s for s in systems)
    for system in systems[1:3]:
        tail = system.split("Без ссылок внутри text.")[-1]
        assert "supports, а не plan" in tail
        assert "Если есть includeIds, сохрани их." in tail and "лишь" not in tail
        assert "1–2 предложения" in tail and "ID можно повторять" in tail
        if middle in ("fact59", "s59"):
            assert tail.endswith(f"fact58→{middle}→action:e102")
        else:
            assert middle not in system and "fact58" not in system
