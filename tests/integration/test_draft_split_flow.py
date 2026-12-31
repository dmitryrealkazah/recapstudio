from contextlib import nullcontext
from copy import deepcopy
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.generation.dialogue import Json
from backend.generation.fact_draft import generate_draft, validate_draft
from backend.generation.fact_roles import Sources
from backend.generation.story_memory import assemble
from backend.inference.server import Cancelled, ServerError
from tests.integration.test_draft_selection_flow import _series
from tests.integration.test_fact_draft_flow import (
    STAGES,
    VERSION,
    _answer,
    _request,
    passage,
)
from tests.integration.test_fact_review_flow import _TARGET, _reply


def _parts(data: Json, *texts: str) -> Json:
    return {
        "parts": [
            {"sourceId": row["sourceId"], "text": text}
            for row, text in zip(data["supports"], texts, strict=True)
        ]
    }


# @verifies REQ-FACT-008
# @verifies REQ-PLT-002
@pytest.mark.parametrize("failed", ["plan", "recap"])
def test_rebuild_only_dependent_tail(failed: str) -> None:
    story, speech, memory, edits = _series(7)
    card = edits["scenes"][0]
    blocks = card["blocks"]
    edits["scenes"] = [
        {**card, "blocks": group} for group in (blocks[:1], blocks[1:-1], blocks[-1:])
    ]
    edits["editFields"] = {"blockText": ["e4"]}
    goal = {"minutes": 1, "wordsPerMinute": 20, "excludeIds": ["fact3", "fact5"]}
    calls: list[tuple[str, Json]] = []
    progress = Mock()
    attempts = 0
    connections = []

    def chat(model: str, body: Json) -> Json:
        nonlocal attempts
        stage, data = _request(body)
        if stage == "boundaries":
            return _reply({"ends": {f"s{s[0]}": 1 for s in data["scenes"]}})
        if stage not in ("plan", "recap"):
            return _reply(_answer(stage, data))
        assert model == ("recap" if stage == "recap" else "test")
        calls.append((stage, data))
        ids = data["blockIds"]
        if stage == failed and ids == [2, 4, 6]:
            attempts += 1
            if stage == "plan":
                return _reply({"text": "Стемнело. Поезд задержался."})
            if attempts == 1:
                return _reply(_parts(data, "Он ждал,", "поезд стоял,", "темнело."))
            # @verifies REQ-GEN-011
            assert "Не начинай ни одну часть" in body["messages"][0]["content"]
            if attempts == 2:
                return _reply(_parts(data, "Стемнело.", "Поезд стоял.", "Похолодало."))
            return _reply(
                _parts(data, "Пассажир " * 31 + "ждал,", "темнело,", "холодало.")
            )
        if stage == "plan":
            return _reply({"text": f"Пассажир ожидал поезд {len(calls)}."})
        if ids == [4, 6]:
            return _reply(_parts(data, "Пассажир всё ещё ждал,", "но поезд опаздывал."))
        return _reply(
            passage(
                data,
                {
                    1: "Пассажир долго ждал поезд на платформе.",
                    2: "На платформе стемнело.",
                    7: "Поезд прибыл на станцию.",
                }[ids[0]],
            )
        )

    def connect(target: Json, *args: object, **kwargs: object) -> nullcontext[Mock]:
        connections.append(target["model"])
        return nullcontext(Mock(chat=lambda body: chat(target["model"], body)))

    models = dict.fromkeys(STAGES, _TARGET)
    models["recap"] = {**_TARGET, "model": "recap"}
    with patch("backend.generation.dialogue.connect", connect):
        answer = generate_draft(
            story,
            speech,
            memory,
            models,
            Event(),
            progress,
            VERSION,
            analysis=edits,
            goal=goal,
        )
    assert attempts == 3
    assert connections == ["test", "recap"] * (2 if failed == "recap" else 1)
    assert [r["blockIds"] for r in answer["plan"]] == [[1], [2], [4, 6], [7]]
    for stage in ("plan", "recap"):
        requests = [d for s, d in calls if s == stage and d["blockIds"] != [2, 4, 6]]
        if failed == "recap" and stage == "plan":
            assert requests.pop(1)["blockIds"] == [7]
        assert [d["previous"] for d in requests] == [None] + [
            r["text"] for r in answer[stage][:-1]
        ]
        # @verifies REQ-PLT-006
        assert [d["factIds"] for d in requests] == [
            ["fact1"],
            ["fact2"],
            ["fact4", "fact6"],
            ["fact7"],
        ]
        assert requests[1]["throughMs"] < requests[2]["throughMs"]
        assert not requests[1]["changes"][0]["blocks"]
        assert requests[2]["changes"][0]["blocks"]
    assert [d["plan"] for d in requests] == [r["text"] for r in answer["plan"]]
    assert [d["targetWords"] for d in requests[1:]] == [4, 6, 4]
    assert sum(len(p["text"].split()) for p in answer["recap"]) == 20
    assert [c["sourceId"] for r in answer["recap"] for c in r["claims"]] == answer[
        "selection"
    ]["selectedIds"]
    # @verifies REQ-FACT-001
    for row in answer["recap"]:
        for claim in row["claims"]:
            fact = next(f for f in memory["facts"] if f["id"] == claim["sourceId"])
            assert claim["segmentIds"] == fact["segmentIds"]
            assert claim["eventIds"] == fact["eventIds"]
    values = [call.args[0] / call.args[1] for call in progress.call_args_list]
    assert values == sorted(values) and values[-1] == 1
    validate_draft(answer, VERSION, memory, story, speech, Event(), edits, goal)
    answer["recap"][1]["claims"][0]["sourceId"] = "fact4"
    with pytest.raises(ValueError):
        validate_draft(answer, VERSION, memory, story, speech, Event(), edits, goal)


# @verifies REQ-FACT-008
def test_nested_split_reserves_final_word_without_spending_prefix_twice() -> None:
    story, speech, memory, edits = _series(3)
    goal = {"minutes": 1, "wordsPerMinute": 12}
    calls: list[list[int]] = []
    prefix = "Пассажир ждал поезд на пустой платформе с утра до вечера."

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage != "recap":
            return _reply(_answer(stage, data))
        ids = data["blockIds"]
        calls.append(ids)
        if len(ids) == 3:
            return _reply(passage(data, "Пассажир ждал. Стемнело. Похолодало."))
        if len(ids) == 2:
            assert data["targetWords"] == 2
            return _reply(_parts(data, "Стемнело,", "поезд опоздал."))
        if ids == [1]:
            return _reply(passage(data, prefix))
        assert data["targetWords"] == 1
        if ids == [2] and calls.count(ids) == 1:
            return _reply(passage(data, "Поезд опоздал."))
        return _reply(passage(data, "Стемнело." if ids == [2] else "Похолодало."))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        answer = generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, _TARGET),
            Event(),
            Mock(),
            VERSION,
            analysis=edits,
            goal=goal,
        )
    assert calls == [[1, 2, 3]] * 3 + [[1]] + [[2, 3]] * 3 + [[2], [2], [3]]
    assert [r["text"] for r in answer["recap"]] == [prefix, "Стемнело.", "Похолодало."]
    validate_draft(answer, VERSION, memory, story, speech, Event(), edits, goal)


# @verifies REQ-GEN-015
# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    "bad", ["foreign", "order", "length", "refusal", "transport", "stop", "single"]
)
def test_no_split_for_invalid_reply_or_single_author_block(bad: str) -> None:
    story, speech, memory, edits = _series(3)
    if bad == "single":
        edits["scenes"][0]["blocks"] = [
            {"text": "Ожидание", "eventIds": ["e1", "e2", "e3"]}
        ]
    before = deepcopy((story, speech, memory, edits))
    stop = Event()
    calls = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage not in ("plan", "recap"):
            return _reply(_answer(stage, data))
        calls.append(stage)
        if stage == "plan":
            return _reply(_answer(stage, data))
        row = _parts(data, "Стемнело.", "Похолодало.", "Рассвело.")
        if len(calls) == 2:
            if bad == "foreign":
                row["parts"][1]["text"] = "Он ждал."
                row["parts"][-1]["sourceId"] = "fact99"
            if bad == "order":
                row["parts"].reverse()
            if bad == "transport":
                raise ServerError("Нет связи.")
            if bad in ("length", "refusal"):
                result = _reply(row)
                choice = result["choices"][0]
                if bad == "length":
                    choice["finish_reason"] = "length"
                else:
                    choice["message"]["refusal"] = "Нет."
                return result
        if bad == "stop" and len(calls) == 4:
            stop.set()
        return _reply(row)

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        pytest.raises(Cancelled if bad == "stop" else ServerError),
    ):
        generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, _TARGET),
            stop,
            Mock(),
            VERSION,
            analysis=edits,
        )
    assert calls == ["plan"] + ["recap"] * (1 if bad in ("transport", "refusal") else 3)
    assert (story, speech, memory, edits) == before


# @verifies REQ-FACT-008
# @verifies REQ-GEN-011
@pytest.mark.parametrize("lost", ["rumor", "negation"])
@pytest.mark.parametrize("same_part", [False, True])
@pytest.mark.parametrize("fault", ["pronoun", "sentences"])
def test_prose_failure_cannot_hide_semantic_error(
    lost: str, same_part: bool, fault: str
) -> None:
    story, speech, base, edits = _series(3)
    card = edits["scenes"][0]
    edits["scenes"] = [
        {**card, "blocks": group} for group in (card["blocks"][:1], card["blocks"][1:])
    ]
    index = 1 if same_part else 2
    phrase = "По слухам, поезд пришёл." if lost == "rumor" else "Поезд не пришёл."
    speech["segments"][index]["text"] = phrase
    story["events"][index]["text"] = phrase
    fact = base["facts"][index]
    fact["text"] = phrase
    fact["roles"]["action"] = "пришёл" if lost == "rumor" else "не пришёл"
    memory = assemble(
        VERSION,
        story,
        speech,
        base["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    calls = []

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "boundaries":
            return _reply({"ends": {f"s{s[0]}": 1 for s in data["scenes"]}})
        if stage not in ("plan", "recap"):
            return _reply(_answer(stage, data))
        calls.append((stage, data["blockIds"]))
        if stage == "plan" or data["blockIds"] == [1]:
            return _reply(_answer(stage, data))
        assert data["blockIds"] == [2, 3], "Недопустимое дробление"
        first = "Он пришёл." if same_part else "Он ждал."
        if fault == "sentences":
            first += " Стемнело."
        return _reply(
            _parts(data, first, "Похолодало." if same_part else "Поезд пришёл.")
        )

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        pytest.raises(ServerError) as error,
    ):
        generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, _TARGET),
            Event(),
            Mock(),
            VERSION,
            analysis=edits,
        )
    assert (
        calls
        == [("plan", [1]), ("plan", [2, 3]), ("recap", [1])] + [("recap", [2, 3])] * 3
    )
    message = (
        "Потерян статус сообщения."
        if lost == "rumor"
        else "Изменилось отрицание действия."
    )
    assert str(error.value.__cause__) == message
