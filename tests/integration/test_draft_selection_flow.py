import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from threading import Event
from typing import cast
from unittest.mock import Mock, patch

import pytest

from backend.cache.files import publish_new
from backend.contracts.generation import Dialogue, Transcript
from backend.generation import draft_claims
from backend.generation.dialogue import Json
from backend.generation.fact_draft import generate_draft, validate_draft
from backend.generation.fact_roles import Sources
from backend.generation.facts import generate_facts
from backend.generation.story_memory import assemble
from backend.inference.server import Cancelled, ServerError
from backend.ipc import insight_commands, recheck_commands, scene_commands
from backend.ipc.insight_commands import request
from backend.project import Draft, create_project
from tests.integration.test_fact_draft_flow import (
    STAGES,
    VERSION,
    _answer,
    _request,
    passage,
)
from tests.integration.test_fact_review_flow import _TARGET, _reply
from tests.integration.test_fact_roles_flow import _claim
from tests.integration.test_facts_flow import _fact, _sources
from tests.integration.test_facts_flow import _reply as facts_reply
from tests.integration.test_selection_links_flow import selection_response
from tests.integration.test_story_selection_flow import _answer as selection_reply
from tests.integration.test_story_selection_flow import _episode


def _separate_threads(data: Json) -> Json:
    ids = [row[0] for row in data["scenes"]]
    return {
        "threads": [{"sceneIds": {f"s{n}": int(n == i) for n in ids}} for i in ids],
        "links": [],
    }


def respond(body: Json) -> Json:
    stage, data = _request(body)
    if stage in ("storySelection", "selectionCheck"):
        return _reply(selection_response(stage, data, selection_reply()))
    if stage in ("plan", "recap"):
        if data["selectedQuestionIds"]:
            return _reply(passage(data, "Отправитель неизвестен."))
        if data["selectedActionIds"]:
            return _reply(passage(data, data["events"][-1]["text"]))
        return _reply(passage(data, "Он сомневается."))
    return _reply(_answer(stage, data))


def analysis() -> Json:
    return {
        "analysisId": "edit",
        "dialogueId": "d",
        "edited": True,
        "editFields": {
            "title": ["e1"],
            "blockText": ["v3"],
            "summary:e1": ["Авторский итог"],
        },
        "scenes": [
            {
                "title": "Поздний секрет",
                "summary": "Машинная часть\nАвторский итог",
                "importance": "high",
                "blocks": [
                    {"text": "Сомнения", "eventIds": ["e1"]},
                    {"text": "Погода", "eventIds": ["v1", "v2"]},
                    {"text": "Автор уточнил", "eventIds": ["v3", "v4"]},
                ],
            }
        ],
    }


def _series(count: int) -> tuple[Dialogue, Transcript, Json, Json]:
    story, speech = _sources(count)
    sample = _episode()[2]["facts"][0]
    facts = []
    story["events"] = []
    edits = analysis()
    edits["editFields"] = {}
    card = edits["scenes"][0]
    card["blocks"] = []
    for i, segment in enumerate(speech["segments"], 1):
        eid, sid = f"e{i}", segment["segmentId"]
        text = f"Он ждал поезд {i}."
        segment["text"] = text
        story["events"].append({"eventId": eid, "segmentIds": [sid], "text": text})
        card["blocks"].append({"text": text, "eventIds": [eid]})
        fact = deepcopy(sample)
        fact.update(
            id=f"fact{i}",
            text=text,
            segmentIds=[sid],
            eventIds=[eid],
            kind="belief",
            startMs=segment["startMs"],
            endMs=segment["endMs"],
            revealedMs=segment["endMs"],
        )
        for person in fact["participants"].values():
            person["segmentId"] = sid
        facts.append(fact)
    return (
        story,
        speech,
        assemble(
            VERSION, story, speech, facts, Sources(story, speech, None, {}, None), {}
        ),
        edits,
    )


# @verifies REQ-SCN-004
# @verifies REQ-PLT-006
@pytest.mark.parametrize("owner", [1, 2, 3])
def test_split_scene_uses_actual_source_not_previous_cursor(owner: int) -> None:
    story, speech, memory, edits = _series(3)
    first, second, tail = story["events"]
    card = edits["scenes"][0]
    left, right, last = card["blocks"]
    edits["scenes"] = [
        {**card, "title": "Начало", "blocks": [left]},
        {**card, "title": "Продолжение", "blocks": [right]},
    ]
    edits["editFields"] = {"title": ["e1", "e2"], "blockText": ["e1", "e2"]}
    if owner != 3:
        story["events"].remove(tail)
    if owner == 3:
        second["frames"] = [{"frameId": "f4", "timeMs": 400}]
        tail["frames"] = [{"frameId": "f5", "timeMs": 500}]
        edits["scenes"].append({**card, "title": "Конец", "blocks": [last]})
        edits["editFields"]["title"].append("e3")
        fact = memory["facts"][2]
        fact["kind"] = "suspicion"
    elif owner == 2:
        first["frames"] = [{"frameId": "f1", "timeMs": 100}]
        second["frames"] = [{"frameId": "f4", "timeMs": 400}]
        fact = memory["facts"][1]
        speech["segments"][1]["endMs"] = 200
        fact.update(endMs=200, revealedMs=200, kind="suspicion")
    else:
        fact = memory["facts"][0]
        fact.update(
            segmentIds=["s0", "s2"], endMs=280, revealedMs=280, kind="suspicion"
        )
    memory = assemble(
        VERSION, story, speech, [fact], Sources(story, speech, None, {}, None), {}
    )
    expected = [
        [fact["id"]] if n == owner else [] for n in range(1, len(story["events"]) + 1)
    ]

    def chat(body: Json) -> Json:
        name, data = _request(body)
        if name in ("threads", "threadText", "boundaries"):
            ids = [s[0] for s in data["scenes"]]
            assert data["selected"] == {str(i): expected[i - 1] for i in ids}
            assert [r[1] for r in data["sources"]] == [expected[i - 1] for i in ids]
            assert [f["id"] for f in data.get("facts", [])] == (
                [fact["id"]] if owner in ids else []
            )
            if owner in ids:
                assert (
                    data["throughMs"]
                    >= data["sources"][ids.index(owner)][0]
                    >= fact["endMs"]
                )
            if name == "threads":
                return _reply(_separate_threads(data))
        if name in ("plan", "recap"):
            assert data["sceneIds"] == [owner]
            if owner != 1:
                assert (
                    data["throughMs"] == fact["endMs"]
                    and not data["facts"][0]["eventIds"]
                )
                assert all(
                    k not in str(data)
                    for k in ("e2", "e3", "f4", "f5", "Начало", "Продолжение", "Конец")
                )
            else:
                assert data["throughMs"] == 280 and data["facts"][0]["eventIds"] == [
                    "e1"
                ]
                assert "Продолжение" not in str(data) and "Начало" in str(data)
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(
            story, speech, memory, {}, Event(), Mock(), VERSION, analysis=edits
        )
    for level in ("scenes", "threads"):
        assert [row["factIds"] for row in result[level]] == expected
        assert [row["selectedFactIds"] for row in result[level]] == expected
        changed = deepcopy(result)
        changed[level][1 if owner != 2 else 0]["selectedFactIds"] = [fact["id"]]
        with pytest.raises(ValueError):
            validate_draft(changed, VERSION, memory, story, speech, Event(), edits)
    assert result["plan"][0]["sceneIds"] == [owner]
    validate_draft(result, VERSION, memory, story, speech, Event(), edits)
    result["plan"][0]["sceneIds"] = [1] if owner == 2 else [2]
    with pytest.raises(ValueError):
        validate_draft(result, VERSION, memory, story, speech, Event(), edits)


# @verifies REQ-SCN-004
# @verifies REQ-PLT-006
@pytest.mark.parametrize("shared_first", [True, False])
def test_simultaneous_shared_fact_preserves_snapshot_order(shared_first: bool) -> None:
    story, speech, memory, edits = _series(3)
    card = edits["scenes"][0]
    edits["scenes"] = [
        {**card, "blocks": card["blocks"][:1]},
        {**card, "blocks": card["blocks"][1:]},
    ]
    shared, local, _ = memory["facts"]
    shared.update(
        segmentIds=["s0", "s1"], eventIds=["e1", "e2"], endMs=180, revealedMs=180
    )
    story["events"][0]["frames"] = [{"frameId": "f1", "timeMs": 180}]
    if not shared_first:
        # e1 уже занят другим снимком: общий факт идёт на e2 после него.
        local.update(segmentIds=["s0"], eventIds=["e1"], startMs=0)
        speech["segments"][0]["endMs"] = 180
        for person in local["participants"].values():
            person["segmentId"] = "s0"
    ordered = [shared, local] if shared_first else [local, shared]
    memory = assemble(
        VERSION, story, speech, ordered, Sources(story, speech, None, {}, None), {}
    )
    expected = (
        [[shared["id"]], [shared["id"], local["id"]]]
        if shared_first
        else [[local["id"], shared["id"]], [shared["id"]]]
    )

    def chat(body: Json) -> Json:
        name, data = _request(body)
        if name == "threads":
            assert [r[1] for r in data["sources"]] == expected
            return _reply(_separate_threads(data))
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(
            story, speech, memory, {}, Event(), Mock(), VERSION, analysis=edits
        )
    blocks = [b for scene in result["scenes"] for b in scene["blocks"]]
    assert [(b["throughMs"], b["factIds"]) for b in blocks[:2]] == [
        (180, [f["id"]]) for f in ordered
    ]
    for level in ("scenes", "threads"):
        for key in ("factIds", "selectedFactIds"):
            assert [row[key] for row in result[level]] == expected
    validate_draft(result, VERSION, memory, story, speech, Event(), edits)
    result["scenes"][int(shared_first)]["factIds"].reverse()
    with pytest.raises(ValueError):
        validate_draft(result, VERSION, memory, story, speech, Event(), edits)


# @verifies REQ-FACT-008
# @verifies REQ-PLT-006
def test_mixed_action_before_late_voice() -> None:
    story, speech = _sources(1)
    event = story["events"][0]
    event["text"] = "Прячет конверт."
    event["frames"] = [{"frameId": "f3", "timeMs": 120}]
    event["roles"] = {
        "actor": [
            {
                "sourceId": "f3",
                "basis": "frame",
                "faceId": "p7",
                "confirmed": False,
                "name": "",
                "quote": "",
            }
        ],
        "subject": [],
        "speaker": [],
        "addressee": [],
    }
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply()
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            {
                "speakers": [
                    dict(
                        speech["segments"][0],
                        basis="direct",
                        faceId="p1",
                        frameIds=["f4"],
                    )
                ]
            },
            faces={3: [{"id": "p7", "name": "Ира"}], 4: [{"id": "p1", "name": "Олег"}]},
            frame_time=lambda key: int(key[1:]) * 40,
            memory_id=VERSION,
        )

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "storySelection":
            assert data["left"][0]["later"][-1]["at"] == 160
        if stage in ("plan", "recap"):
            assert data["throughMs"] == 120 and data["selectedActionIds"] == [
                "action:e1"
            ]
            assert data["events"][0]["visualNote"] == "Прячет конверт."
            assert all(key not in str(data) for key in ("Олег", "f4", "p1"))
        return _reply(_answer(stage, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(
            story,
            speech,
            memory,
            {},
            Event(),
            Mock(),
            VERSION,
            goal={"includeIds": ["action:e1"]},
        )
    assert [b["eventIds"] for s in result["scenes"] for b in s["blocks"]] == [["e1"]]
    claim = result["recap"][0]["claims"][0]
    assert claim["status"]["kind"] == "mixed"
    assert claim["frameIds"] == ["f3"] and not claim["segmentIds"]
    assert claim["status"]["actors"][0]["confirmed"] is False
    validate_draft(result, VERSION, memory, story, speech, Event())


# @verifies REQ-SCN-002
# @verifies REQ-PLT-002
@pytest.mark.parametrize("long_block", [False, True])
def test_plan_boundaries_and_small_context(long_block: bool) -> None:
    story, speech, memory, edits = _series(32 if long_block else 6)
    card = edits["scenes"][0]
    target = _TARGET.copy()
    if long_block:
        target["context"] = 12288
        card["blocks"] = [
            {
                "text": "Авторский текст целиком",
                "eventIds": [e["eventId"] for e in story["events"]],
            }
        ]
        edits["editFields"] = {"blockText": ["e1"]}
    else:
        edits["scenes"] = [
            {**card, "blocks": card["blocks"][i : i + 2]} for i in range(0, 6, 2)
        ]
    seen = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        if long_block:
            assert (
                sum(len(m["content"].encode()) for m in body["messages"])
                + len(json.dumps(body["response_format"]))
                <= 12288 - 2048
            )
        if name == "boundaries":
            return _reply(
                {"ends": {f"s{s[0]}": int(s[0] in (2, 3)) for s in data["scenes"]}}
            )
        if name in ("plan", "recap") and "Авторский текст целиком" in str(data):
            seen.append((name, data["throughMs"]))
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, target),
            Event(),
            Mock(),
            VERSION,
            analysis=edits,
        )
    assert [k for p in result["plan"] for k in p["selectedFactIds"]] == [
        f["id"] for f in memory["facts"]
    ]
    if long_block:
        assert 1 < len(result["plan"]) < 32
        assert seen == [("plan", 3180), ("recap", 3180)]
        assert all(b["authorBlock"] == 1 for b in result["scenes"][0]["blocks"])
    else:
        assert [p["blockIds"] for p in result["plan"]] == [[1, 2, 3, 4], [5, 6]]
    validate_draft(result, VERSION, memory, story, speech, Event(), edits)


# @verifies REQ-FACT-008
def test_author_plan_does_not_repeat_fact_for_late_knowledge() -> None:
    story, speech, memory, edits = _series(1)
    fact = memory["facts"][0]
    fact.update(
        important=False,
        knownBy=["Ира"],
        knowledge=[
            {"person": "Ира", "characterId": "", "kind": "belief", "sinceMs": 140}
        ],
    )
    memory = assemble(
        VERSION, story, speech, [fact], Sources(story, speech, None, {}, None), {}
    )
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(
            Mock(chat=lambda body: _reply(_answer(*_request(body))))
        ),
    ):
        result = generate_draft(
            story, speech, memory, {}, Event(), Mock(), VERSION, analysis=edits
        )
    assert [b["throughMs"] for b in result["scenes"][0]["blocks"]] == [80, 140]
    for key in ("plan", "recap"):
        (point,) = result[key]
        assert point["throughMs"] == 140 and point["selectedFactIds"] == ["fact1"]
    validate_draft(result, VERSION, memory, story, speech, Event(), edits)


# @verifies REQ-GEN-008
# @verifies REQ-PLT-002
@pytest.mark.parametrize("minutes", [1, 3])
def test_equal_priority_empty_answer_covers_whole_series(minutes: int) -> None:
    story, speech, memory, edits = _series(128)
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(
            Mock(chat=lambda body: _reply(_answer(*_request(body))))
        ),
    ):
        result = generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, _TARGET),
            Event(),
            Mock(),
            VERSION,
            analysis=edits,
            goal={"minutes": minutes, "wordsPerMinute": 120},
        )
    chosen = [k for p in result["plan"] for k in p["selectedFactIds"]]
    assert len(chosen) == 30 * minutes
    assert chosen[0] == "fact1" and chosen[-1] == "fact128"
    assert {(int(k[4:]) - 1) // 32 for k in chosen} == set(range(4))
    assert not result["selection"]["outcomes"]


# @verifies REQ-GEN-008
# @verifies REQ-PLT-002
@pytest.mark.parametrize("dense_first", [True, False])
def test_recap_density_and_two_complete_claims_in_a_long_plan(
    dense_first: bool,
) -> None:
    story, speech, memory, edits = _series(94)
    sizes = ([4, 1] if dense_first else [1, 4]) + [2] * 27 + [1] * 35
    card = edits["scenes"][0]
    edits["scenes"] = []
    start = 0
    for size in sizes:
        edits["scenes"].append({**card, "blocks": card["blocks"][start : start + size]})
        if size == 4:
            for i in range(start, start + size):
                text = f"Пассажир ждал поезд номер {i + 1} на платформе до вечера."
                memory["facts"][i]["text"] = text
                speech["segments"][i]["text"] = text
                story["events"][i]["text"] = text
        start += size
    memory = assemble(
        VERSION,
        story,
        speech,
        memory["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    goal = {"minutes": 7, "wordsPerMinute": 120}
    targets = []
    sentences = [
        "Пассажир долго ждал свой поезд на пустой платформе.",
        "К вечеру на станцию пришёл ещё один пассажир.",
    ]

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "boundaries":
            return _reply({"ends": {f"s{s[0]}": 1 for s in data["scenes"]}})
        if stage not in ("plan", "recap"):
            return _reply(_answer(stage, data))
        n = data["sceneIds"][0]
        dense = len(data["selectedFactIds"]) == 4
        if stage == "plan":
            assert "targetWords" not in data
            tail = "у входа на старую станцию"
            if dense:
                tail += " до вечера"
            elif n <= 2:
                tail = "вечером"
            return _reply({"text": f"Герой ждал свой поезд номер {n} {tail}."})
        targets.append(data["targetWords"])
        if dense:
            assert sum(len(f["text"].split()) for f in data["facts"]) == 36
            return _reply(
                {
                    "parts": [
                        {"sourceId": s["sourceId"], "text": t}
                        for s, t in zip(data["supports"][:2], sentences, strict=True)
                    ]
                }
            )
        return _reply(passage(data, f"Пассажир ждал поезд {n}."))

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
    assert len(answer["selection"]["selectedIds"]) == 94
    assert len(answer["plan"]) == len(targets) == 64
    assert sum(len(p["text"].split()) for p in answer["plan"]) == 702
    i = sizes.index(4)
    assert targets[i] > 13 > targets[1 - i]
    point = answer["recap"][i]
    assert point["text"] == " ".join(sentences) and len(point["text"].split()) == 16
    # @verifies REQ-FACT-008
    assert [c["sourceId"] for c in point["claims"]] == point["selectedFactIds"][:2]
    saved = json.loads(json.dumps(answer))
    validate_draft(saved, VERSION, memory, story, speech, Event(), edits, goal)
    assert saved == answer


# @verifies REQ-GEN-008
# @verifies REQ-PLT-002
def test_shorter_draft_keeps_required_chain_and_only_its_sources() -> None:
    story, speech, memory = _episode()
    goal = {"minutes": 1, "wordsPerMinute": 14, "includeIds": ["action:v4"]}

    def write(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "recap" and data["selectedActionIds"]:
            assert data["includeIds"] == ["action:v4"]
            return _reply(
                {"parts": [{"sourceId": "action:v4", "text": "Достаёт письмо."}]}
            )
        return respond(body)

    server = Mock(chat=Mock(side_effect=write))
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        short, long = [
            generate_draft(
                story,
                speech,
                memory,
                {},
                Event(),
                Mock(),
                VERSION,
                goal={**goal, "minutes": n},
            )
            for n in (1, 2)
        ]
    assert len(short["plan"]) < len(long["plan"])
    assert short["selection"]["wordBudget"] == 14
    assert short["selection"]["mandatoryIds"] == [
        "action:v1",
        "action:v3",
        "action:v4",
        "fact1",
    ]
    assert short["scenes"][0]["actionIds"] == [f"action:v{i}" for i in range(1, 5)]
    for row in [
        short["scenes"][0],
        short["threads"][0],
        short["plan"][-1],
        short["recap"][-1],
    ]:
        assert row["selectedActionIds"] == ["action:v1", "action:v3", "action:v4"]
    assert long["plan"][-1]["selectedQuestionIds"] == ["s1"]
    pages = [_request(c.args[0]) for c in server.chat.call_args_list]
    first = [data for stage, data in pages if stage == "plan"][:2]
    assert all("дождь" not in str(d) and "action:v2" not in str(d) for d in first)
    assert "action:v4" not in str(first[0])
    assert first[1]["events"][-1]["action"]["frameIds"] == ["f4"]
    (claim,) = short["recap"][-1]["claims"]
    assert claim["sourceId"] == "action:v4" and claim["frameIds"] == ["f4"]
    validate_draft(short, VERSION, memory, story, speech, Event(), goal=goal)
    for key in ("scenes", "threads", "plan", "recap"):
        bad = deepcopy(short)
        bad[key][0]["selectedFactIds"].append("foreign")
        with pytest.raises(ValueError):
            validate_draft(bad, VERSION, memory, story, speech, Event())
    bad = deepcopy(short)
    bad["selection"]["dependencies"][0]["toId"] = "foreign"
    with pytest.raises(ValueError):
        validate_draft(bad, VERSION, memory, story, speech, Event())


# @verifies REQ-SCN-004
# @verifies REQ-PLT-006
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("separate", [False, True])
def test_author_boundaries_and_no_future_summary(legacy: bool, separate: bool) -> None:
    story, speech, memory = _episode()
    edits = analysis()
    card = edits["scenes"][0]
    card.update(
        title="Поздний секрет: дождь", summary="Машинная часть\nАвторский итог: дождь"
    )
    edits["editFields"]["summary:e1"] = ["Авторский итог: дождь"]
    if separate:
        card["blocks"][1:2] = [
            {"text": "Ключ", "eventIds": ["v1"]},
            {"text": "дождь", "eventIds": ["v2"]},
        ]
        edits["editFields"]["blockText"].append("v2")
    else:
        card["blocks"][1]["text"] = "Ключ и дождь"
        edits["editFields"]["blockText"].append("v1")
    if legacy:
        del edits["editFields"]
    goal = {"theme": "Секрет отправителя", "excludeIds": ["action:v2"]}
    server = Mock(chat=Mock(side_effect=respond))
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        result = generate_draft(
            story,
            speech,
            memory,
            {},
            Event(),
            Mock(),
            VERSION,
            goal=goal,
            analysis=edits,
        )
    assert result["analysisId"] == "edit"
    assert [b["eventIds"] for b in result["scenes"][0]["blocks"] if b["eventIds"]] == [
        b["eventIds"] for b in card["blocks"]
    ]
    pages = [_request(c.args[0]) for c in server.chat.call_args_list]
    assert not any(stage in ("blocks", "scenes") for stage, _ in pages)
    for stage, data in pages:
        if stage in ("plan", "recap"):
            assert "Секрет отправителя" not in str(
                data
            ) and "Машинная часть" not in str(data)
            assert "action:v2" not in str(data) and "дождь" not in str(data)
            if legacy:
                assert data["changes"][0]["legacy"] and "Поздний секрет" not in str(
                    data
                )
            elif data["throughMs"] < 160:
                assert "Поздний секрет" not in str(data) and "Автор уточнил" not in str(
                    data
                )
            elif data["throughMs"] == 160:
                assert "Поздний секрет" not in str(data) and "Автор уточнил" in str(
                    data
                )
            else:
                assert "summaryParts" not in data["changes"][0]
                assert "title" not in data["changes"][0]
    validate_draft(result, VERSION, memory, story, speech, Event(), edits)
    edits["scenes"][0]["blocks"][-2]["eventIds"].pop()
    edits["scenes"][0]["blocks"][-1]["eventIds"].insert(0, "v2")
    with pytest.raises(ValueError):
        validate_draft(result, VERSION, memory, story, speech, Event(), edits)


# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    ("goal", "message"),
    [
        ({"theme": "Тема", "excludeIds": ["action:v1"]}, "предпосылки"),
        ({"minutes": 1, "wordsPerMinute": 1}, "без потери смысла"),
        ({"includeIds": ["foreign"]}, "Чужие"),
    ],
)
def test_impossible_before_prose(goal: Json, message: str) -> None:
    server = Mock(chat=Mock(side_effect=respond))
    with (
        patch("backend.generation.dialogue.connect", return_value=nullcontext(server)),
        pytest.raises(ValueError, match=message),
    ):
        generate_draft(*_episode(), {}, Event(), Mock(), VERSION, goal=goal)
    stages = [_request(c.args[0])[0] for c in server.chat.call_args_list]
    if message == "Чужие":
        assert not stages
    else:
        assert len(stages) >= 2 and stages[-1] == "selectionCheck"
        assert all(stage == "storySelection" for stage in stages[:-1])


# @verifies REQ-FACT-008
def test_empty_refusal_wrong_reply_and_stop() -> None:
    episode = _episode()
    stop = Event()
    server = Mock()
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        server.chat.side_effect = lambda body: _reply(
            selection_response(*_request(body))
        )
        with pytest.raises(ValueError, match="Пустой отбор"):
            generate_draft(
                *episode,
                {},
                stop,
                Mock(),
                VERSION,
                goal={"excludeIds": ["fact1", *[f"action:v{n}" for n in range(1, 5)]]},
            )
        server.chat.side_effect = None
        server.chat.return_value = _reply({})
        with pytest.raises(ServerError, match="неверный ответ"):
            generate_draft(*episode, {}, stop, Mock(), VERSION)
        server.chat.return_value = {
            "choices": [{"message": {"content": " "}, "finish_reason": "stop"}]
        }
        with pytest.raises(ServerError, match="пустой ответ"):
            generate_draft(*episode, {}, stop, Mock(), VERSION)
        server.chat.return_value = {"choices": [{"message": {"refusal": "Нет"}}]}
        with pytest.raises(ServerError, match="отказалась"):
            generate_draft(*episode, {}, stop, Mock(), VERSION)

        def cancel(body: Json) -> Json:
            stop.set()
            return _reply(selection_response(*_request(body)))

        server.chat.side_effect = cancel
        with pytest.raises(Cancelled):
            generate_draft(*episode, {}, stop, Mock(), VERSION)


# @verifies REQ-PLT-006
# @verifies REQ-FACT-008
def test_required_late_speaker_without_knowledge_and_legacy_timeline() -> None:
    story, speech = _sources(1)
    phrase = speech["segments"][0]
    phrase["text"] = "Я вернусь."
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _claim("s0", phrase["text"], kind="plan", action="вернуться")
        )
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            {"speakers": [dict(phrase, basis="direct", faceId="p1", frameIds=["f3"])]},
            faces={3: [{"id": "p1", "name": "Антон"}, {"id": "p2", "name": "Лишний"}]},
            frame_time=lambda key: int(key[1:]) * 40,
            memory_id=VERSION,
        )

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "storySelection":
            assert data["names"] == {"p1": "Антон"}
        if stage in ("plan", "recap"):
            assert data["throughMs"] == 120
            assert data["names"] == {"p1": "Антон"}
            assert "Скрытый финал" not in str(data)
        return _reply(_answer(stage, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(
            story,
            speech,
            memory,
            {},
            Event(),
            Mock(),
            VERSION,
            goal={"theme": "Скрытый финал", "includeIds": ["fact1"]},
        )
    assert [b["selectedFactIds"] for b in result["scenes"][0]["blocks"]] == [
        [],
        ["fact1"],
    ]
    assert result["plan"][0]["blockIds"] == [2]
    validate_draft(result, VERSION, memory, story, speech, Event())
    result["plan"][0]["throughMs"] = 80
    with pytest.raises(ValueError):
        validate_draft(result, VERSION, memory, story, speech, Event())

    # Сохранённый формат T135 не получал дополнительного снимка.
    scope = {
        "memoryId": VERSION,
        "throughMs": 80,
        "factIds": ["fact1"],
        "actionIds": [],
        "segmentIds": ["s0"],
    }
    point = {**scope, "blockIds": [1], "sceneIds": [1], "text": "Звучит обещание."}
    old = {
        "memoryId": VERSION,
        "facts": memory["facts"],
        "storyDigest": memory["storyDigest"],
        "scenes": [
            {
                **scope,
                "blocks": [
                    {**scope, "itemCount": 1, "eventIds": ["e1"], "text": "Обещание."}
                ],
            }
        ],
        "threads": [{**scope, "sceneIds": [1]}],
        "links": [],
        "plan": [point],
        "recap": [point],
    }
    validate_draft(old, VERSION, memory, story, speech, Event())
    assert "selection" not in old


# @verifies REQ-SCN-002
# @verifies REQ-PLT-001
def test_repeated_action_different_actors_and_unverified_mixed() -> None:
    story, speech = _sources(1)
    faces = {}
    for n, ids in enumerate([["p1"], ["p2", "p3"], ["p1"]], 1):
        faces[n] = [
            {"id": k, "name": {"p1": "Ира", "p2": "Олег", "p3": "Антон"}[k]}
            for k in ids
        ]
        story["events"].append(
            {
                "eventId": f"v{n}",
                "text": "Берёт письмо." if n < 3 else "Говорят, что он взял письмо.",
                "segmentIds": [] if n < 3 else ["s0"],
                "frames": [{"frameId": f"f{n}", "timeMs": 100 + n * 40}],
                "roles": {
                    "speaker": [],
                    "subject": [],
                    "addressee": [],
                    "actor": [
                        {
                            "sourceId": f"f{n}",
                            "basis": "frame",
                            "faceId": k,
                            "name": "",
                            "quote": "",
                            "confirmed": False,
                        }
                        for k in ids
                    ],
                },
            }
        )
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _fact()
        )
        memory = generate_facts(
            story, speech, None, Event(), Mock(), memory_id=VERSION, faces=faces
        )

    def chat(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "storySelection":
            assert all(row["id"] != "action:v3" for row in data["left"])
            assert not any(
                a["confirmed"] for r in data["left"] for a in r.get("actorEvidence", [])
            )
        if stage in ("plan", "recap"):
            assert data["names"] == {"p2": "Олег", "p3": "Антон"}
            assert not data["speech"] and "Говорят" not in str(data)
            (row,) = data["events"]
            assert len(row["action"]["actors"]) == 2 and not any(
                p["confirmed"] for p in row["action"]["actors"]
            )
        return _reply(_answer(stage, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        answer = generate_draft(
            story,
            speech,
            memory,
            {},
            Event(),
            Mock(),
            VERSION,
            goal={"includeIds": ["action:v2"], "excludeIds": ["fact1", "action:v1"]},
        )
        with pytest.raises(ValueError, match="не подтверждён"):
            generate_draft(
                story,
                speech,
                memory,
                {},
                Event(),
                Mock(),
                VERSION,
                goal={"includeIds": ["action:v3"]},
            )
    thread = answer["threads"][0]
    assert thread["actionIds"] == ["action:v1", "action:v2", "action:v3"]
    assert thread["selectedActionIds"] == ["action:v2"]
    sources = draft_claims.Sources(memory).at(
        {**thread, "selectedActionIds": ["action:v1", "action:v2"]}, {"v1", "v2"}
    )
    a, b = sources
    parts = [
        {"sourceId": a, "text": "Взяли письмо,"},
        {"sourceId": b, "text": "а он взял письмо."},
    ]
    with pytest.raises(ValueError, match="местоимением"):
        draft_claims.assemble(parts, sources, None)
    parts[1]["text"] = "а затем письмо взяли снова."
    claims = draft_claims.assemble(parts, sources, None)["claims"]
    assert [a["characterId"] for a in claims[1]["status"]["actors"]] == ["p2", "p3"]


# @verifies REQ-SCN-003
# @verifies REQ-SCN-004
def test_ipc_reopens_only_matching_edit_and_rechecks_at_publication(
    tmp_path: Path,
) -> None:
    story, speech, _ = _episode()
    choice = Mock(
        project=create_project(tmp_path, Draft("Тест", 5)),
        film="film",
        narrative=None,
        question=None,
    )
    choice.scenes.source.key = "source"
    choice.scenes.source.dialogue_id = "d"
    choice.scenes.analysis_id = "edit"
    edits = analysis()
    choice.scenes.check.return_value = (story, edits)
    inputs = recheck_commands.Inputs(
        story, speech, cast(scene_commands.Analysis, edits), None, None
    )
    choice.inputs.return_value = inputs
    choice.insight = request({"kind": "facts"}, "generateInsight")
    with (
        patch("backend.generation.facts.connect") as conn,
        patch("backend.project.admission.admit") as admit,
    ):
        admit.return_value.pts = [0, 100, 120, 140, 160]
        admit.return_value.film.source.time_base = 0.001
        admit.return_value.film.source.fps = 25
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _fact()
        )
        saved = recheck_commands.run(choice, "memory", Event(), Mock(), publish_new)
    assert saved["event"] == "insightReady"
    goal = {"minutes": 2, "wordsPerMinute": 60, "excludeIds": ["action:v2"]}
    choice.insight = request(
        {"kind": "draft", "memoryId": saved["insightId"], "draftGoal": goal},
        "generateInsight",
    )
    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=respond)),
    ):
        done = recheck_commands.run(choice, "draft", Event(), Mock(), publish_new)
        assert done["event"] == "insightReady"
        choice.inputs.side_effect = [inputs, None]
        stale = recheck_commands.run(choice, "stale", Event(), Mock(), publish_new)
        assert stale["event"] == "failed"
    choice.inputs.side_effect = None
    reopened = next(insight_commands.records(choice, done["insightId"]))
    assert reopened["summary"]["draftGoal"] == goal
    assert (
        reopened["summary"]["claimsVersion"] == reopened["answer"]["claimsVersion"] == 1
    )
    n, claim = next(
        (n, p["claims"][0])
        for n, p in enumerate(reopened["answer"]["recap"], 1)
        if p["claims"][0]["frames"]
    )
    address = {
        "paragraph": n,
        "claim": 1,
        "sourceId": claim["sourceId"],
        "frameId": claim["frameIds"][0],
    }
    reader = Event()
    with (
        patch("backend.ipc.cast_commands.source_key", return_value="film"),
        patch(
            "backend.generation.recheck_frames.claim_frame",
            return_value={**claim["frames"][0], "png": "YWJj"},
        ) as decode,
    ):
        for edit in ({"sourceId": "foreign"}, {"frameId": "f2"}, {"claim": 100}):
            choice.insight = request(
                {"insightId": done["insightId"], "claimFrame": {**address, **edit}},
                "insight",
            )
            with pytest.raises(ValueError):
                recheck_commands.read(choice, reader)
        decode.assert_not_called()
        choice.insight = request(
            {"insightId": done["insightId"], "claimFrame": address}, "insight"
        )
        image = recheck_commands.read(choice, reader)
        assert (
            image["result"] is None and cast(Json, image["claimFrame"])["png"] == "YWJj"
        )
        decode.assert_called_once_with(choice.project, claim["frames"][0], reader)
    assert next(insight_commands.records(choice, done["insightId"])) == reopened
    # Даже с пересчитанной привязкой нельзя удалить лишь часть нового формата.
    saved_sources = insight_commands.dependencies(choice, reopened["summary"], inputs)
    old = deepcopy(reopened)
    key = insight_commands.prefix(choice, False) + done["insightId"]
    with (
        patch.object(insight_commands, "Files") as files,
        patch.object(insight_commands, "dependencies", return_value=saved_sources),
    ):
        files.return_value.keys.return_value = [key]

        def replay() -> Json:
            old["storyBinding"] = insight_commands.story_binding(
                choice, saved_sources, old
            )
            files.return_value.get.return_value = json.dumps(old).encode()
            return next(insight_commands.records(choice, done["insightId"]))

        del old["summary"]["claimsVersion"]
        with pytest.raises(ValueError, match="версия утверждений"):
            replay()
        del old["answer"]["claimsVersion"]
        with pytest.raises(ValueError, match="версия утверждений"):
            replay()
        for paragraph in old["answer"]["recap"]:
            del paragraph["claims"]
        assert replay() == old
    assert reopened["answer"]["scenes"][0]["title"] == "Поздний секрет"
    choice.scenes.check.assert_called_with(with_edits=True)
    assert len(list(insight_commands.records(choice, None))) == 2
    choice.scenes.analysis_id = "other"
    assert not list(insight_commands.records(choice, done["insightId"]))
