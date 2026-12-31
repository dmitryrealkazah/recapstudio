import json
from threading import Event
from unittest.mock import Mock

import pytest

from backend.generation import draft_claims
from backend.generation.dialogue import Json, _Budget
from backend.generation.narrative import draft_passage
from backend.inference.server import ContextOverflow
from tests.integration.test_fact_draft_flow import _request
from tests.integration.test_fact_review_flow import _reply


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

    # Последний запрос с обеими подсказками должен помещаться ещё до первой попытки.
    last = bodies[-1]
    size = sum(len(m["content"].encode()) for m in last["messages"])
    size += len(json.dumps(last["response_format"]).encode()) + 512
    limits = Mock(target=None)
    limits.input_budget.return_value = size - 1
    with pytest.raises(ContextOverflow):
        run(limits)
    assert server.chat.call_count == 3

    limits.input_budget.return_value = size
    data["plan"] = "Дверь закрылась."
    data["previous"] = result["text"]
    run(limits)
    assert server.chat.call_count == 5
    for call in server.chat.call_args_list[3:]:
        assert hint not in call.args[0]["messages"][0]["content"]
