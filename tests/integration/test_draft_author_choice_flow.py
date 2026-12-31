from contextlib import nullcontext
from copy import deepcopy
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.generation.dialogue import Json, _Budget
from backend.generation.fact_draft import generate_draft, validate_draft
from backend.generation.fact_roles import Sources
from backend.generation.narrative import fits_passages
from backend.generation.scenes import _input_json
from backend.generation.story_memory import assemble
from backend.inference.server import ServerError
from tests.integration.test_draft_selection_flow import _series, respond
from tests.integration.test_fact_draft_flow import (
    STAGES,
    VERSION,
    _answer,
    _request,
    passage,
)
from tests.integration.test_fact_review_flow import _TARGET, _reply
from tests.integration.test_story_selection_flow import _episode


# @verifies REQ-FACT-008
# @verifies REQ-PLT-002
@pytest.mark.parametrize("case", ["retry", "exhausted", "split", "impossible"])
def test_reserve_one_word_per_author_choice_in_last_point(case: str) -> None:
    split = case in ("split", "impossible")
    count = 5 if split else 3
    story, speech, memory, edits = _series(count)
    last = [f"fact{count - 1}", f"fact{count}"]
    edits["scenes"][0]["blocks"][-2:] = [
        {"text": "На станции", "eventIds": [f"e{count - 1}", f"e{count}"]}
    ]
    budget = count * 4
    goal = {
        "minutes": 1,
        "wordsPerMinute": budget,
        "includeIds": ["fact1", *last] if split else last,
    }
    prefix = "Пассажир ждал поезд на пустой платформе с утра до вечера."
    if split:
        prefix = "На небольшой станции у старого леса " + prefix.lower()
    calls: list[list[int]] = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage != "recap":
            return _reply(_answer(stage, data))
        ids = data["blockIds"]
        calls.append(ids)
        if ids == [1]:
            assert data["targetWords"] == (5 if split else 4)
            if case in ("exhausted", "impossible") or (not split and len(calls) == 1):
                return _reply(passage(data, "Вчера " + prefix.lower()))
            assert split or "не более 10 слов" in body["messages"][0]["content"]
            return _reply(passage(data, prefix))
        if ids == [2, 3]:
            return _reply(passage(data, "Пассажир ждал. Стемнело. Рассвело."))
        if ids == [count - 1]:
            assert data["includeIds"] == last
            assert data["targetWords"] == 2
            return _reply(
                {
                    "parts": [
                        {"sourceId": last[0], "text": "Похолодало."},
                        {"sourceId": last[1], "text": "Рассвело."},
                    ]
                }
            )
        assert data["targetWords"] == 1
        return _reply(passage(data, "Стемнело." if ids == [2] else "Опустело."))

    def run() -> Json:
        return generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, _TARGET),
            Event(),
            Mock(),
            VERSION,
            goal=goal,
            analysis=edits,
        )

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        if case == "exhausted":
            with pytest.raises(ServerError, match="доступно 10"):
                run()
            assert calls == [[1]] * 3
            return
        if case == "impossible":
            with pytest.raises(ValueError, match="Бюджет слов"):
                run()
            assert calls == [[1]] + [[2, 3]] * 3
            return
        result = run()
    expected = [[1]] + [[2, 3]] * 3 + [[2], [3], [4]] if split else [[1], [1], [2]]
    assert calls == expected
    assert result["recap"][0]["text"] == prefix
    assert sum(len(row["text"].split()) for row in result["recap"]) == budget
    assert [c["sourceId"] for c in result["recap"][-1]["claims"]] == last
    validate_draft(result, VERSION, memory, story, speech, Event(), edits, goal)


# @verifies REQ-PLT-002
# @verifies REQ-FACT-008
def test_author_action_between_spoken_blocks_gets_its_own_point() -> None:
    story, speech, base, edits = _series(3)
    action = "Пассажир спрятал билет."
    story["events"].insert(
        1,
        {
            "eventId": "v1",
            "segmentIds": [],
            "text": action,
            "frames": [{"frameId": "f3", "timeMs": 120}],
        },
    )
    edits["scenes"][0]["blocks"].insert(1, {"eventIds": ["v1"], "text": action})
    memory = assemble(
        VERSION,
        story,
        speech,
        base["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    goal = {"minutes": 1, "wordsPerMinute": 30}
    bodies: list[Json] = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage in ("plan", "recap"):
            bodies.append(body)
            if data["selectedActionIds"] and not data["selectedFactIds"]:
                return _reply(passage(data, action))
        return _reply(_answer(stage, data))

    def run(settings: Json) -> Json:
        bodies.clear()
        with patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ):
            answer = generate_draft(
                story,
                speech,
                memory,
                dict.fromkeys(STAGES, _TARGET),
                Event(),
                Mock(),
                VERSION,
                goal=settings,
                analysis=edits,
            )
        validate_draft(answer, VERSION, memory, story, speech, Event(), edits, settings)
        return answer

    automatic = run(goal)
    assert [p["blockIds"] for p in automatic["plan"]] == [[1, 2, 3, 4]]
    original = bodies.copy()
    run({**goal, "includeIds": []})
    assert bodies == original
    chosen = run({**goal, "includeIds": ["action:v1"]})
    assert chosen["scenes"] == automatic["scenes"]
    assert chosen["selection"]["wordBudget"] == 30
    for stage in ("plan", "recap"):
        rows = chosen[stage]
        assert [p["blockIds"] for p in rows] == [[1], [2], [3, 4]]
        assert [p["throughMs"] for p in rows] == [80, 120, 280]
        assert rows[1]["text"] == action
        requests = [d for name, d in map(_request, bodies) if name == stage]
        assert requests[1]["facts"] == [] and requests[1]["speech"] == []
        assert "action:v1" not in str(requests[0])
        assert all("includeIds" not in data for data in requests)
    (claim,) = chosen["recap"][1]["claims"]
    assert claim["sourceId"] == "action:v1" and claim["frameIds"] == ["f3"]


# @verifies REQ-FACT-008
@pytest.mark.parametrize("explicit", [False, True])
def test_context_estimate_and_claims_distinguish_author_from_model(
    explicit: bool,
) -> None:
    story, speech, memory = _episode()
    goal: Json = {"minutes": 1, "wordsPerMinute": 14}
    if explicit:
        goal["includeIds"] = ["action:v3"]

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage in ("plan", "recap") and data["selectedActionIds"]:
            assert data.get("includeIds", []) == goal.get("includeIds", [])
            if stage == "recap":
                return _reply(
                    {
                        "parts": [
                            {"sourceId": "action:v3", "text": "Ящик открыли ключом."}
                        ]
                    }
                )
            return _reply({"text": "Ящик открыли ключом."})
        return respond(body)

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        patch(
            "backend.generation.fact_draft.fits_passages", wraps=fits_passages
        ) as fits,
    ):
        result = generate_draft(
            story, speech, memory, {}, Event(), Mock(), VERSION, goal=goal
        )
    assert "action:v4" in result["selection"]["mandatoryIds"]
    assert [c["sourceId"] for c in result["recap"][-1]["claims"]] == ["action:v3"]
    assert [call.args[0].get("includeIds") for call in fits.call_args_list] == [
        None,
        ["action:v3"] if explicit else None,
    ]
    validate_draft(result, VERSION, memory, story, speech, Event(), goal=goal)


# @verifies REQ-FACT-008
# @verifies REQ-PLT-002
@pytest.mark.parametrize("omissions", [0, 1, 3])
def test_multiple_explicit_choices_require_local_claims_only_on_generation(
    omissions: int,
) -> None:
    story, speech, memory, edits = _series(6)
    edits["scenes"][0]["blocks"] = [
        {"text": "На перроне", "eventIds": ["e1", "e2", "e3"]},
        {"text": "У кассы", "eventIds": ["e4", "e5"]},
        {"text": "Отъезд", "eventIds": ["e6"]},
    ]
    original = deepcopy(edits)
    goal = {
        "includeIds": ["fact5", "fact3", "fact1"],
        "minutes": 1,
        "wordsPerMinute": 24,
    }
    calls: list[tuple[str, int]] = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage not in ("plan", "recap"):
            return _reply(_answer(stage, data))
        (block,) = data["blockIds"]
        calls.append((stage, block))
        expected = {1: ["fact1", "fact3"], 2: ["fact5"]}.get(block)
        assert data.get("includeIds") == expected
        system = body["messages"][0]["content"]
        assert ("includeIds" in system) == bool(expected)
        if block == 1:
            assert "fact5" not in str(data)
        if stage == "plan" or block == 3:
            return _reply(_answer(stage, data))
        if block == 2:
            return _reply(
                {"parts": [{"sourceId": "fact5", "text": "Пассажир ждал поезд 5."}]}
            )
        assert [s["sourceId"] for s in data["supports"]] == ["fact1", "fact2", "fact3"]
        attempt = calls.count(("recap", 1))
        if attempt > 1:
            assert "Пропущен выбор автора" in system
        # Даже правильный текст с другой допустимой опорой не засчитывается.
        return _reply(
            {
                "parts": [
                    {"sourceId": "fact1", "text": "Пассажир ждал поезд 1."},
                    {
                        "sourceId": "fact2" if attempt <= omissions else "fact3",
                        "text": "Пассажир ждал поезд 3.",
                    },
                ]
            }
        )

    def run() -> Json:
        return generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, _TARGET),
            Event(),
            Mock(),
            VERSION,
            goal=goal,
            analysis=edits,
        )

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        patch(
            "backend.generation.fact_draft.fits_passages", wraps=fits_passages
        ) as fits,
    ):
        if omissions == 3:
            with pytest.raises(ServerError, match="пропущен выбор автора: fact3"):
                run()
            assert calls == [("plan", i) for i in (1, 2, 3)] + [("recap", 1)] * 3
            assert edits == original
            return
        result = run()
    assert calls.count(("recap", 1)) == omissions + 1
    estimates = [call.args[0] for call in fits.call_args_list]
    assert [row.get("includeIds") for row in estimates] == [
        ["fact1", "fact3"],
        ["fact5"],
        None,
    ]
    assert "fact5" not in str(estimates[0])
    assert result["selection"]["wordBudget"] == 24
    assert edits == original
    assert [b["eventIds"] for b in result["scenes"][0]["blocks"]] == [
        b["eventIds"] for b in edits["scenes"][0]["blocks"]
    ]
    first = result["recap"][0]
    assert [claim["sourceId"] for claim in first["claims"]] == ["fact1", "fact3"]
    validate_draft(result, VERSION, memory, story, speech, Event(), edits, goal)
    # Старый вариант мог сохранить только первую часть с её точной опорой.
    first["claims"].pop()
    first["text"] = first["claims"][0]["text"]
    validate_draft(result, VERSION, memory, story, speech, Event(), edits, goal)


# @verifies REQ-FACT-008
@pytest.mark.parametrize("stage", ["plan", "recap"])
def test_context_reserves_local_choice_and_instruction(stage: str) -> None:
    ids = ["fact1", "fact2", "action:v4"]
    supports = [{"sourceId": key, "segmentIds": [], "frameIds": []} for key in ids]
    base: Json = {"selectedFactIds": ids[:2], "selectedActionIds": ids[2:]}
    limit = Mock(target=_TARGET)
    limits = dict.fromkeys(("plan", "recap"), _Budget(_TARGET))
    limits[stage] = limit

    def minimum(payload: Json) -> int:
        # Ограничиваем только проверяемую стадию, ищем первый допустимый байт.
        low, high = 0, _Budget(_TARGET).available
        while low < high:
            mid = (low + high) // 2
            limit.input_budget.return_value = mid
            if fits_passages(payload, limits, 24, supports):
                high = mid
            else:
                low = mid + 1
        return low

    plain = minimum(base)
    for local in (ids[:1], ids[:2], ids):
        chosen = {**base, "includeIds": local}
        extra = len(_input_json(chosen).encode()) - len(_input_json(base).encode())
        assert minimum(chosen) > plain + extra
