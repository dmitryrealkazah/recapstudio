"""Контракт ограниченного отбора варианта и независимой проверки связей."""

import json
from itertools import combinations
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.generation.dialogue import Json, _Budget
from backend.generation.draft_selection import choose
from backend.generation.fact_roles import Sources
from backend.generation.facts import generate_facts
from backend.generation.story_memory import assemble
from backend.generation.story_selection import prepare_selection, replay_selection
from backend.inference.server import Cancelled, ServerError
from tests.integration.test_fact_draft_flow import VERSION, _request
from tests.integration.test_fact_review_flow import _TARGET, _reply
from tests.integration.test_facts_flow import _fact, _sources
from tests.integration.test_facts_flow import _reply as facts_reply
from tests.integration.test_story_selection_flow import (
    EMPTY,
    LIMITS,
    _answer,
    _episode,
    _several_sources,
)


def selection_response(stage: str, data: Json, proposals: Json | None = None) -> Json:
    """Клиент для синтетических примеров. По умолчанию везде явно нет связи."""
    plan = proposals or {"choices": [], "dependencies": [], "outcomes": []}
    if stage == "selectionCheck":
        answer = {}
        for field, (a, b) in data["pairs"].items():
            requires = any(
                d["fromId"] == a["id"]
                and d["toId"] == b["id"]
                and d["kind"] == "requires"
                for d in plan["dependencies"]
            )
            shown = any(
                d["startId"] == a["id"]
                and d["endId"] == b["id"]
                and d["status"] == "shown"
                for d in plan["outcomes"]
            )
            answer[field] = {
                (True, True): "both",
                (True, False): "requires",
                (False, True): "shown",
                (False, False): "none",
            }[requires, shown]
        return answer
    assert stage == "storySelection"
    ends = {r["id"] for r in data["right"] or data["left"]}

    def key(rid: str, sid: str = "", sentence: str = "") -> str:
        return next(
            str(k)
            for k, v in data["evidence"].items()
            if v[0] == rid
            and (not sid or v[1] == sid)
            and (not sentence or v[2:] == [sentence])
        )

    result = dict.fromkeys(data["slots"], "none")
    for field, rid in data["slots"].items():
        if field.startswith("c"):
            for c in plan["choices"]:
                if c["id"] == rid:
                    flag = {(True, True): "b", (True, False): "i", (False, True): "m"}[
                        c["important"], c["required"]
                    ]
                    result[field] = flag + key(rid, c.get("sourceId", ""))
            continue
        skipped = data["excluded"].get(field, [])
        excluded = {(k[0], data["evidence"][k[1:]][0]) for k in skipped if k != "u"}
        if (
            not data["right"]
            and "u" not in skipped
            and any(
                o["startId"] == rid and o["status"] == "unknown"
                for o in plan["outcomes"]
            )
        ):
            result[field] = "u"
            continue
        for d in plan["dependencies"]:
            target = d["toId"]
            if (
                d["fromId"] == rid
                and target in ends
                and (d["kind"][0], target) not in excluded
            ):
                a = key(rid, d.get("fromSourceId", ""), d.get("fromSentence", ""))
                b = key(target, d.get("sourceId", ""), d.get("sentence", ""))
                result[field] = f"{d['kind'][0]}{a}:{b}"
                break
        else:
            for o in plan["outcomes"]:
                target = o["endId"]
                if o["startId"] != rid:
                    continue
                if (
                    target not in ends
                    or ("s", target) in excluded
                    or ("o", target) in excluded
                ):
                    continue
                end = key(target, o.get("sourceId", ""), o.get("sentence", ""))
                result[field] = (
                    "o" + end
                    if o["status"] == "open"
                    else "s" + key(rid, o.get("fromSourceId", "")) + ":" + end
                )
                break
    return result


def _domains(body: Json) -> dict[str, list[str]]:
    schema = body["response_format"]["json_schema"]["schema"]
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    fields = schema["properties"]
    assert fields and set(schema["required"]) == fields.keys()
    assert all(v["type"] == "string" and v["enum"] for v in fields.values())
    return {k: v["enum"] for k, v in fields.items()}


# @verifies REQ-FACT-008
# @verifies REQ-PLT-002
@pytest.mark.parametrize("negative", ["none", "uncertain", "opposite"])
def test_blind_confirmation_precedes_priority_and_prerequisite_closure(
    negative: str,
) -> None:
    story, speech, memory = _episode()
    proposed = _answer()
    proposed["dependencies"].append(
        {"kind": "requires", "fromId": "action:v2", "toId": "action:v4"}
    )
    proposed["outcomes"] = [
        {"startId": "action:v2", "endId": "action:v3", "status": "shown"}
    ]
    verified = []

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "storySelection":
            return _reply(selection_response(stage, data, proposed))
        assert stage == "selectionCheck"
        assert (
            set(data) == {"pairs", "names"}
            and _domains(body).keys() == data["pairs"].keys()
        )
        for token in (
            "Проверочная тема",
            "reason",
            "requires",
            "shown",
            "important",
            "goal",
            "changes",
            "slots",
        ):
            assert token not in str(data)
        reply = {}
        for k, (a, b) in data["pairs"].items():
            verified.append((a["id"], b["id"]))
            if a["id"] == "action:v2":
                assert a["quote"] == "Идёт дождь."
                reply[k] = (
                    negative
                    if negative != "opposite"
                    else ("shown" if b["id"] == "action:v4" else "requires")
                )
            else:
                reply[k] = "requires"
        return _reply(reply)

    result = prepare_selection(
        story,
        speech,
        memory,
        VERSION,
        Mock(chat=respond),
        Event(),
        LIMITS,
        changes={},
        theme="Проверочная тема",
        exclude=("action:v2",),
    )
    assert result and len(verified) == len(set(verified)) == 4
    assert result["requiredIds"] == ["action:v1", "action:v3", "action:v4"]
    assert not result["outcomes"] and not result["originalOutcomes"]
    assert len(result["dependencies"]) == 2 and all(
        r["fromId"] != "action:v2" for r in result["dependencies"]
    )
    settings = {"theme": "Проверочная тема", "excludeIds": ["action:v2"]}
    assert replay_selection(memory, VERSION, result, settings) == result
    selected = choose(memory, result, settings, {})
    assert "action:v2" not in selected["mandatoryIds"]


# @verifies REQ-PLT-001
# @verifies REQ-PLT-004
def test_shared_start_multiple_outcomes_and_continuation_excludes_all_aliases() -> None:
    story, speech, memory = _episode()
    plan = {
        **EMPTY,
        "outcomes": [
            {"startId": "fact1", "endId": f"action:v{i}", "status": "shown"}
            for i in (3, 4)
        ],
    }
    scans = []

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        answer = selection_response(stage, data, plan)
        domains = _domains(body)
        if stage == "storySelection":
            assert domains.keys() == data["slots"].keys()
            field = next(
                k
                for k, v in data["slots"].items()
                if v == "fact1" and k.startswith("l")
            )
            scans.append(
                [data["evidence"][k[1:]][0] for k in data["excluded"].get(field, [])]
            )
            for value in domains[field]:
                if value.startswith("s"):
                    assert data["evidence"][value.split(":")[1]][0] not in scans[-1]
        else:
            assert len(answer) == 2
            answer["p0"] = "both"
        return _reply(answer)

    result = prepare_selection(
        story, speech, memory, VERSION, Mock(chat=respond), Event(), LIMITS, changes={}
    )
    assert scans == [[], ["action:v3"], ["action:v3", "action:v4"]]
    assert result and [o["endId"] for o in result["outcomes"]] == [
        "action:v3",
        "action:v4",
    ]
    assert not result["dependencies"]


# @verifies REQ-PLT-006
# @verifies REQ-FACT-008
@pytest.mark.parametrize("kind", ["requires", "shown", "cause"])
@pytest.mark.parametrize("bridge", [False, True])
def test_witness_is_the_chosen_phrase_not_an_adjacent_one(
    kind: str, bridge: bool
) -> None:
    story, speech, memory = _several_sources(bridge)
    limits = _Budget({**_TARGET, "context": 12288}) if bridge else LIMITS
    pair = {
        "fromId": "fact1",
        "fromSourceId": "s1",
        "toId": "action:last",
        "kind": kind,
    }
    if kind == "cause":
        pair.update(
            fromSentence="Взял письмо.", sentence="Благодаря письму нашли отправителя."
        )
    plan = (
        {**EMPTY, "dependencies": [pair]}
        if kind != "shown"
        else {
            **EMPTY,
            "outcomes": [
                {
                    "startId": "fact1",
                    "fromSourceId": "s1",
                    "endId": "action:last",
                    "status": "shown",
                }
            ],
        }
    )
    checks = []

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        assert (
            sum(len(m["content"].encode()) for m in body["messages"])
            + len(json.dumps(body["response_format"]))
            <= limits.available
        )
        answer = selection_response(stage, data, plan)
        if stage == "selectionCheck":
            checks.append(stage)
            a, b = data["pairs"]["p0"]
            assert (a["sourceId"], a["quote"]) == ("s1", speech["segments"][1]["text"])
            assert "открыл ящик" not in str(data) and b["sourceId"] == "last"
        elif any(v != "none" for v in answer.values()):
            assert bool(data["right"]) == bridge
            assert set(data["slots"]) == answer.keys()
            assert all(v in _domains(body)[k] for k, v in answer.items())
        return _reply(answer)

    result = prepare_selection(
        story, speech, memory, VERSION, Mock(chat=respond), Event(), limits, changes={}
    )
    assert result and result == replay_selection(memory, VERSION, result, {})
    if kind == "cause":
        assert (
            not checks
            and result["dependencies"][0]["fromQuote"] == pair["fromSentence"]
        )
    else:
        assert checks == ["selectionCheck"]
        assert len(result["outcomes" if kind == "shown" else "dependencies"]) == 1


# @verifies REQ-FACT-008
# @verifies REQ-PLT-002
@pytest.mark.parametrize("bridge", [False, True])
@pytest.mark.parametrize("first", ["unknown", "cause"])
@pytest.mark.parametrize("confirmed", [False, True])
def test_unknown_or_cause_does_not_replace_required_link(
    bridge: bool, first: str, confirmed: bool
) -> None:
    episode = _several_sources(bridge)
    limits = _Budget({**_TARGET, "context": 12288}) if bridge else LIMITS
    pair = {"fromId": "fact1", "toId": "action:last", "fromSourceId": "s1"}
    plan = {**EMPTY, "dependencies": [{**pair, "kind": "requires"}]}
    if first == "cause":
        plan["dependencies"].insert(
            0,
            {
                **pair,
                "kind": "cause",
                "fromSentence": "Взял письмо.",
                "sentence": "Благодаря письму нашли отправителя.",
            },
        )
    else:
        plan["outcomes"] = [{"startId": "fact1", "endId": "", "status": "unknown"}]
    sent = []

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "selectionCheck":
            assert len(data["pairs"]) == 1
            a, b = data["pairs"]["p0"]
            assert a["quote"] == "Взял письмо. Пошёл домой." and b["quote"].startswith(
                "Темнело."
            )
            return _reply({"p0": "requires" if confirmed else "uncertain"})
        reply = selection_response(stage, data, plan)
        for field, value in reply.items():
            if value != "none":
                sent.append((value[0], bool(data["right"])))
            for previous in data["excluded"].get(field, []):
                assert not any(v.startswith(previous[0]) for v in _domains(body)[field])
        return _reply(reply)

    def run() -> Json | None:
        return prepare_selection(
            *episode,
            VERSION,
            Mock(chat=respond),
            Event(),
            limits,
            changes={},
            include=("action:last",),
            exclude=("fact1",),
        )

    if confirmed:
        with pytest.raises(
            ValueError, match="запрещены обязательные предпосылки.*fact1"
        ):
            run()
    else:
        result = run()
        assert result and result["requiredIds"] == ["action:last"]
        assert [d["kind"] for d in result["dependencies"]] == (
            ["cause"] if first == "cause" else []
        )
        assert [o["status"] for o in result["outcomes"]] == (
            ["unknown"] if first == "unknown" else []
        )
    assert sent == [(first[0], bridge and first == "cause"), ("r", bridge)]


# @verifies REQ-PLT-001
# @verifies REQ-PLT-004
@pytest.mark.parametrize("bridge", [False, True])
@pytest.mark.parametrize(
    "verdicts",
    [("requires", "shown"), ("shown", "requires"), ("none", "both"), ("both", "none")],
)
def test_verdict_is_specific_to_both_witnesses(
    bridge: bool, verdicts: tuple[str, str]
) -> None:
    story, speech, memory = _several_sources(bridge)
    limits = _Budget({**_TARGET, "context": 12288}) if bridge else LIMITS
    plan = {
        **EMPTY,
        "dependencies": [
            {
                "fromId": "fact1",
                "fromSourceId": "s1",
                "toId": "action:last",
                "kind": "cause",
                "fromSentence": "Взял письмо.",
                "sentence": "Благодаря письму нашли отправителя.",
            },
            {
                "fromId": "fact1",
                "fromSourceId": "s0",
                "toId": "action:last",
                "kind": "requires",
            },
        ],
        "outcomes": [
            {
                "startId": "fact1",
                "fromSourceId": "s1",
                "endId": "action:last",
                "status": "shown",
            }
        ],
    }
    checked = []

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "storySelection":
            answer = selection_response(stage, data, plan)
            for field, value in answer.items():
                assert value in _domains(body)[field]
                if value != "none":
                    assert bool(data["right"]) == bridge
                for previous in data["excluded"].get(field, []):
                    assert not any(
                        v.startswith(previous[0]) for v in _domains(body)[field]
                    )
            return _reply(answer)
        result = {}
        for field, (a, b) in data["pairs"].items():
            assert a["id"] == "fact1" and b["id"] == "action:last"
            index = int(a["sourceId"][1:])
            assert a["quote"] == speech["segments"][index]["text"]
            assert b["quote"] == story["events"][-1]["text"]
            checked.append(index)
            result[field] = verdicts[index]
        return _reply(result)

    result = prepare_selection(
        story, speech, memory, VERSION, Mock(chat=respond), Event(), limits, changes={}
    )
    assert result and sorted(checked) == [0, 1]
    assert [d["kind"] for d in result["dependencies"]] == (
        ["cause", "requires"] if verdicts[0] in ("requires", "both") else ["cause"]
    )
    assert bool(result["outcomes"]) == (verdicts[1] in ("shown", "both"))
    assert replay_selection(memory, VERSION, result, {}) == result


# @verifies REQ-PLT-001
# @verifies REQ-PLT-004
@pytest.mark.parametrize("verdict", ["both", "shown", "requires", "uncertain"])
def test_identical_witnesses_need_only_one_blind_check(verdict: str) -> None:
    proposal = {
        **EMPTY,
        "dependencies": [_answer()["dependencies"][0]],
        "outcomes": [{"startId": "action:v1", "endId": "action:v3", "status": "shown"}],
    }
    checks = []

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "storySelection":
            return _reply(selection_response(stage, data, proposal))
        assert list(data["pairs"]) == ["p0"]
        checks.append(stage)
        return _reply({"p0": verdict})

    result = prepare_selection(
        *_episode(), VERSION, Mock(chat=respond), Event(), LIMITS, changes={}
    )
    assert result and checks == ["selectionCheck"]
    assert bool(result["dependencies"]) == (verdict in ("requires", "both"))
    assert bool(result["outcomes"]) == (verdict in ("shown", "both"))


# @verifies REQ-PLT-004
# @verifies REQ-PLT-006
@pytest.mark.parametrize("bridge", [False, True])
def test_checker_sees_the_question_in_its_original_phrase(bridge: bool) -> None:
    story, speech, memory = _episode()
    story["events"].append(
        {
            "eventId": "last",
            "text": ("Он ждал. " * 200 if bridge else "")
            + "Отправитель подписал письмо.",
            "segmentIds": [],
            "frames": [{"frameId": "f9", "timeMs": 300}],
        }
    )
    memory = assemble(
        VERSION,
        story,
        speech,
        memory["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    limits = _Budget({**_TARGET, "context": 12288}) if bridge else LIMITS
    plan = {
        **EMPTY,
        "outcomes": [
            {"startId": "action:v3", "endId": "s1", "status": "open"},
            {"startId": "s1", "endId": "action:last", "status": "shown"},
        ],
    }
    seen = []

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        answer = selection_response(stage, data, plan)
        if stage == "selectionCheck":
            a, b = data["pairs"]["p0"]
            assert a["sourceText"] == "Кто отправитель? Вопрос остаётся открытым."
            assert a["quote"] == "Вопрос остаётся открытым." and a["sourceId"] == "s1"
            assert b["sourceId"] == "last"
            assert all(
                t not in str(data)
                for t in ("shown", "open", "reason", "goal", "excluded")
            )
            seen.append("checked")
        elif any(v.startswith("s") for v in answer.values()):
            assert bool(data["right"]) == bridge
            seen.append("proposed")
        return _reply(answer)

    result = prepare_selection(
        story, speech, memory, VERSION, Mock(chat=respond), Event(), limits, changes={}
    )
    assert result and seen == ["proposed", "checked"]
    assert result["outcomes"][0]["answersId"] == "s1"
    assert replay_selection(memory, VERSION, result, {}) == result


# @verifies REQ-PLT-001
# @verifies REQ-FACT-008
@pytest.mark.parametrize("context", [12288, 65536])
def test_all_directed_pairs_offered_once_without_pairwise_requests(
    context: int,
) -> None:
    story, speech, memory = _episode()
    speech["segments"][1]["text"] = "Пауза."
    for i in range(5, 60):
        story["events"].append(
            {
                "eventId": f"v{i}",
                "text": "Возвращается к почтовому ящику.",
                "segmentIds": [],
                "frames": [{"frameId": f"f{i}", "timeMs": 200 + i}],
            }
        )
    memory = assemble(
        VERSION,
        story,
        speech,
        memory["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    ids = ["fact1", *[f"action:v{i}" for i in range(1, 60)]]
    limits = _Budget({**_TARGET, "context": context})
    choices = []
    pairs = []
    calls = []

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        assert stage == "storySelection"
        calls.append((len(data["left"]), len(data["right"])))
        assert (
            sum(len(m["content"].encode()) for m in body["messages"])
            + len(json.dumps(body["response_format"]))
            <= limits.available
        )
        domains = _domains(body)
        assert len(domains) <= 2 * len(data["left"])
        for field, values in domains.items():
            rid = data["slots"][field]
            assert "none" in values
            if field.startswith("c"):
                assert not data["right"]
                choices.append(rid)
                continue
            for value in values:
                if value.startswith("r"):
                    a, b = value[1:].split(":")
                    assert data["evidence"][a][0] == rid
                    pairs.append((rid, data["evidence"][b][0]))
        return _reply(selection_response(stage, data))

    result = prepare_selection(
        story,
        speech,
        memory,
        VERSION,
        Mock(chat=respond),
        Event(),
        limits,
        changes={},
        minutes=7,
        word_budget=840,
    )
    assert (
        result
        and not result["choices"]
        and not result["outcomes"]
        and not result["dependencies"]
    )
    assert choices == ids and sorted(pairs) == sorted(combinations(ids, 2))
    assert any(b for _, b in calls) and len(calls) < len(pairs)


# @verifies REQ-PLT-006
# @verifies REQ-FACT-008
def test_mixed_witness_and_late_role_are_not_early_speech() -> None:
    story, speech = _sources(1)
    event = story["events"][0]
    event["text"] = "Прячет конверт. Слышно: «Ира, кажется, письмо у меня.»"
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
        "speaker": [],
        "subject": [],
        "addressee": [],
    }
    for n in (140, 180):
        story["events"].append(
            {
                "eventId": f"v{n}",
                "text": "Достаёт конверт.",
                "segmentIds": [],
                "frames": [{"frameId": f"f{n}", "timeMs": n}],
            }
        )
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _fact()
        )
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
            faces={3: [{"id": "p7", "name": ""}], 4: [{"id": "p1", "name": "Олег"}]},
            frame_time=lambda key: {"f3": 120, "f4": 160}.get(key, int(key[1:])),
            memory_id=VERSION,
        )
    plan = {
        **EMPTY,
        "dependencies": [
            {"fromId": "action:e1", "toId": "action:v180", "kind": "requires"}
        ],
    }
    checked = []

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        if stage == "storySelection":
            for field, values in _domains(body).items():
                if data["slots"][field] == "action:e1":
                    for code in values:
                        if ":" in code:
                            assert (
                                data["evidence"][code.split(":")[1]][0] == "action:v180"
                            )
        else:
            a, b = data["pairs"]["p0"]
            checked.append((a["id"], b["id"]))
            assert a["kind"] == "mixed" and a["quote"] == "Прячет конверт."
            assert "кажется" not in str(a) and "roles" not in a
            assert a["later"][-1]["at"] == 160 and a["at"] == 120
        return _reply(selection_response(stage, data, plan))

    result = prepare_selection(
        story, speech, memory, VERSION, Mock(chat=respond), Event(), LIMITS, changes={}
    )
    assert result and checked == [("action:e1", "action:v180")]
    assert result["dependencies"][0]["fromQuote"] == "Прячет конверт."


# @verifies REQ-FACT-008
def test_repeat_of_an_excluded_pair_is_not_a_new_decision() -> None:
    previous: Json = {}

    def respond(body: Json) -> Json:
        stage, data = _request(body)
        assert stage == "storySelection"
        if not previous:
            previous.update(selection_response(stage, data, _answer()))
            return _reply(previous)
        assert data["excluded"]
        return _reply({field: previous[field] for field in data["slots"]})

    server = Mock(chat=Mock(side_effect=respond))
    with pytest.raises(ServerError, match="недопустимое"):
        prepare_selection(
            *_episode(), VERSION, server, Event(), LIMITS, changes={}, theme="Письмо"
        )
    assert server.chat.call_count == 2


# @verifies REQ-FACT-008
@pytest.mark.parametrize("stage", ["storySelection", "selectionCheck"])
@pytest.mark.parametrize(
    "failure",
    ["invalid", "missing", "extra", "refusal", "length", "cancel", "duplicate"],
)
def test_bad_decision_never_becomes_an_empty_selection(
    stage: str, failure: str
) -> None:
    stop = Event()

    def respond(body: Json) -> Json:
        name, data = _request(body)
        answer = selection_response(name, data, _answer())
        if name != stage:
            return _reply(answer)
        key = next(iter(answer))
        if failure == "invalid":
            answer[key] = "foreign"
        elif failure == "missing":
            del answer[key]
        elif failure == "extra":
            answer["foreign"] = "none"
        reply = _reply(answer)
        choice = reply["choices"][0]
        if failure == "refusal":
            choice["message"]["refusal"] = "Нет"
        elif failure == "length":
            choice["finish_reason"] = "length"
        elif failure == "cancel":
            stop.set()
        elif failure == "duplicate":
            choice["message"]["content"] = (
                json.dumps(answer)[:-1] + f',"{key}":"none"}}'
            )
        return reply

    with pytest.raises(Cancelled if failure == "cancel" else ServerError):
        prepare_selection(
            *_episode(),
            VERSION,
            Mock(chat=respond),
            stop,
            LIMITS,
            changes={},
            theme="Письмо",
        )
