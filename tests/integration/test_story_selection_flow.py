import json
from copy import deepcopy
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json, _Budget
from backend.generation.fact_roles import Sources
from backend.generation.facts import generate_facts
from backend.generation.story_memory import assemble
from backend.generation.story_selection import prepare_selection
from backend.inference.server import Cancelled, ContextOverflow, ServerError
from tests.integration.test_fact_draft_flow import VERSION, _request
from tests.integration.test_fact_review_flow import _TARGET, _reply
from tests.integration.test_fact_roles_flow import _claim
from tests.integration.test_facts_flow import _fact, _sources
from tests.integration.test_facts_flow import _reply as facts_reply

LIMITS = _Budget(_TARGET)
EMPTY: Json = {"choices": [], "dependencies": [], "outcomes": []}


# @verifies REQ-FACT-007
# @verifies REQ-FACT-008
def test_mixed_action_uses_event_note_not_speech_or_named_addressee() -> None:
    story, speech = _sources(1)
    event = story["events"][0]
    event["text"] = "Прячет конверт. Слышно: «Ира, кажется, письмо у меня.»"
    event["frames"] = [{"frameId": "f3", "timeMs": 120}]
    event["roles"] = {
        "speaker": [],
        "subject": [],
        "addressee": [],
        "actor": [
            {
                "sourceId": "f3",
                "basis": "frame",
                "faceId": "p7",
                "name": "",
                "quote": "",
                "confirmed": False,
            }
        ],
    }
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _fact(important=False)
        )
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            memory_id=VERSION,
            faces={3: [{"id": "p7", "name": ""}]},
        )
    (action,) = memory["story"]["actions"]
    assert action["basis"] == "mixed" and action["text"] == ""
    assert not memory["facts"][0]["important"]
    choice = {
        "id": "fact1",
        "important": True,
        "required": False,
        "sourceId": "s0",
        "quote": "кажется, письмо у меня",
        "reason": "Подозрение запускает поиск",
    }
    outcome = {
        "startId": "fact1",
        "endId": "action:e1",
        "status": "shown",
        "sourceId": "e1",
        "quote": "Прячет конверт",
        "reason": "Конверт спрятан",
    }
    answer = {**EMPTY, "choices": [choice], "outcomes": [outcome]}
    server = Mock()
    server.chat.return_value = _reply(answer)
    result = prepare_selection(
        story, speech, memory, VERSION, server, Event(), LIMITS, include=("action:e1",)
    )
    assert (
        result
        and result["importantIds"] == ["fact1"]
        and result["requiredIds"] == ["action:e1"]
    )
    assert result["outcomes"][0]["sourceId"] == "e1"
    _, page = _request(server.chat.call_args.args[0])
    fact, mixed = page["left"]
    assert fact["kind"] == "suspicion"
    assert mixed["visualNote"] == {"e1": "Прячет конверт."}
    assert mixed["speech"] == {"s0": speech["segments"][0]["text"]}
    assert mixed["actors"] == ["p7"] and mixed["frameIds"] == ["f3"]
    for source in ("s0", "e1"):
        outcome.update(sourceId=source, quote="кажется, письмо у меня")
        server.chat.return_value = _reply(answer)
        with pytest.raises(ServerError):
            prepare_selection(story, speech, memory, VERSION, server, Event(), LIMITS)

    speech["segments"][0]["text"] = "Я спрятал письмо."
    event["text"] = "Говорит, что спрятал письмо в ящик."
    faces = {3: [{"id": "p7", "name": ""}]}
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _claim("s0", "Я спрятал письмо.", action="спрятать")
        )
        memory = generate_facts(
            story, speech, None, Event(), Mock(), memory_id=VERSION, faces=faces
        )
    outcome.update(quote="спрятал письмо в ящик")
    server.chat.return_value = _reply({**EMPTY, "outcomes": [outcome]})
    with pytest.raises(ServerError):
        prepare_selection(story, speech, memory, VERSION, server, Event(), LIMITS)
    assert _request(server.chat.call_args.args[0])[1]["left"][-1]["visualNote"] == {
        "e1": ""
    }

    speech["segments"][0]["text"] = "Говорят, письмо у него."
    for note in (
        "По слухам, он прячет письмо.",
        "Возможно он прячет письмо.",
        "Она спрятала письмо по версии следствия.",
        "Она спрятала письмо по мнению соседки.",
        "Она спрятала письмо по предварительным данным полиции.",
        "Она спрятала письмо со слов свидетеля.",
        "Она спрятала письмо по рассказу очевидца.",
        "Она спрятала письмо согласно показаниям курьера.",
        "Она спрятала письмо предположительно.",
        "Она спрятала письмо — сообщил очевидец.",
        "Женщина упомянула конверт и передала его.",
        "Она положила конверт на стол. Говорит, что письмо у него.",
    ):
        event["text"] = note
        with patch("backend.generation.facts.connect") as conn:
            conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
                _claim("s0", speech["segments"][0]["text"], kind="uncertain")
            )
            memory = generate_facts(
                story, speech, None, Event(), Mock(), memory_id=VERSION, faces=faces
            )
        sentence = note.split(". ")[0].rstrip(".")
        outcome.update(quote=sentence, reason="Проверка заметки")
        server.chat.return_value = _reply({**EMPTY, "outcomes": [outcome]})
        if note.startswith("Она положила"):
            result = prepare_selection(
                story, speech, memory, VERSION, server, Event(), LIMITS
            )
            assert result and result["outcomes"][0]["status"] == "shown"
            expected = "Она положила конверт на стол."
        else:
            with pytest.raises(ServerError):
                prepare_selection(
                    story, speech, memory, VERSION, server, Event(), LIMITS
                )
            expected = ""
        mixed = _request(server.chat.call_args.args[0])[1]["left"][-1]
        assert mixed["uncheckedNote"] == note and mixed["visualNote"] == {
            "e1": expected
        }


# @verifies REQ-FACT-008
@pytest.mark.parametrize("basis", ["reply", "introduction"])
def test_role_frames_keep_own_phrase_not_address(basis: str) -> None:
    story, speech = _sources(2)
    if basis == "reply":
        texts = ("Ты отец?", "Да, я отец.")
        address, anchor, name = 0, 1, "Ты"
    else:
        texts = ("Меня зовут Ира.", "Ира, ты здесь?")
        address, anchor, name = 1, 0, "Ира"
    voices = []
    for i, seg in enumerate(speech["segments"]):
        seg["text"] = texts[i]
        voices.append(dict(seg, basis="direct", faceId=f"p{i}", frameIds=[f"f{i}"]))
    claim = _claim(f"s{address}", texts[address], kind="uncertain", addressee=name)
    claim["segmentIds"] = ["s0", "s1"]
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(claim)
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            {"speakers": voices},
            faces={i: [{"id": f"p{i}", "name": ""}] for i in range(2)},
            frame_time=lambda key: (
                200 if key == "f1" and basis == "reply" else int(key[1:]) * 100 + 40
            ),
            memory_id=VERSION,
        )
    server = Mock()
    server.chat.return_value = _reply(EMPTY)
    prepare_selection(story, speech, memory, VERSION, server, Event(), LIMITS)
    (row,) = _request(server.chat.call_args.args[0])[1]["left"]
    if basis == "reply":
        assert "addressee" not in row["roles"]
        (row,) = row["later"]
        assert row["at"] == 200
    assert row["roles"]["addressee"] == [
        f"p{anchor}",
        basis,
        f"s{address}",
        f"s{anchor}",
        f"f{anchor}",
        name,
    ]


# @verifies REQ-FACT-008
@pytest.mark.parametrize("relation", [True, False])
def test_late_voice_and_knowledge_not_used_for_earlier_edge(relation: bool) -> None:
    story, speech = _sources(2)
    first, second = speech["segments"]
    first["text"] = (
        "Я подозреваю, что Виктор — отец Лены."
        if relation
        else "Я знаю, что дверь открыта."
    )
    story["events"].append(
        {
            "eventId": "early",
            "text": "Темнеет.",
            "segmentIds": [],
            "frames": [{"frameId": "f9", "timeMs": 100}],
        }
    )
    hints = {
        "speakers": [
            dict(first, basis="direct", faceId="p1", frameIds=["f3"]),
            dict(second, basis="direct", faceId="p2", frameIds=["f3"]),
        ]
    }
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _claim(
                "s0",
                first["text"],
                kind="suspicion" if relation else "knowledge",
                speaker="Я",
                action="подозревать" if relation else "знать",
            )
        )
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            hints,
            faces={
                3: [
                    {"id": "p1", "name": "Имя"},
                    {"id": "p2", "name": "Виктор"},
                    {"id": "p3", "name": "Лена"},
                ]
            },
            frame_time=lambda key: 100 if key == "f9" else int(key[1:]) * 40,
            memory_id=VERSION,
        )
    server = Mock()
    choice = {
        "id": "fact1",
        "important": True,
        "required": True,
        "quote": first["text"],
        "sourceId": "s0",
        "reason": "Позиция героя",
    }
    server.chat.return_value = _reply({**EMPTY, "choices": [choice]})
    result = prepare_selection(
        story, speech, memory, VERSION, server, Event(), LIMITS, theme="Позиция героя"
    )
    assert result and result["choices"][0]["availableMs"] == 120
    fact, action, phrase = _request(server.chat.call_args.args[0])[1]["left"]
    (late,) = fact.pop("later")
    assert (
        fact["at"] == 80
        and "p1" not in str(fact)
        and "knowledge" not in fact
        and "relation" not in fact
    )
    assert action["at"] == 100 and late["at"] == 120
    assert late["roles"]["speaker"][:4] == ["p1", "direct", "s0", "f3"]
    assert late["knowledge"][0]["sinceMs"] == 120
    assert late["knowledge"][0]["characterId"] == "p1"
    if relation:
        assert late["relation"]["status"] == "suspicion"
    assert phrase["roles"]["voices"] == [["p2", "direct", "s1", "f3"]]
    assert "knowledge" not in phrase
    edge = {
        "fromId": "fact1",
        "fromSourceId": "s0",
        "fromQuote": first["text"],
        "toId": "action:early",
        "kind": "requires",
        "sourceId": "early",
        "quote": "Темнеет",
        "reason": "Поздняя опора",
    }
    server.chat.return_value = _reply({**EMPTY, "dependencies": [edge]})
    with pytest.raises(ServerError):
        prepare_selection(story, speech, memory, VERSION, server, Event(), LIMITS)


def _episode() -> tuple[Dialogue, Transcript, Json]:
    story, speech = _sources(2)
    speech["segments"][1]["text"] = "Кто отправитель? Вопрос остаётся открытым."
    for i, text in enumerate(
        (
            "Подкладывает ключ.",
            "Идёт дождь.",
            "Открывает ящик ключом.",
            "Достаёт письмо.",
        ),
        1,
    ):
        story["events"].append(
            {
                "eventId": f"v{i}",
                "text": text,
                "segmentIds": [],
                "frames": [{"frameId": f"f{i}", "timeMs": 80 + i * 20}],
            }
        )
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _fact()
        )
        memory = generate_facts(story, speech, None, Event(), Mock(), memory_id=VERSION)
    return story, speech, memory


def _answer() -> Json:
    proof = {"sourceId": "v4", "quote": "Достаёт письмо", "reason": "Письмо найдено"}
    return {
        "choices": [{"id": "action:v4", "important": False, "required": True, **proof}],
        "dependencies": [
            {
                "fromId": "action:v1",
                "fromSourceId": "v1",
                "fromQuote": "Подкладывает ключ",
                "toId": "action:v3",
                "kind": "requires",
                "sourceId": "v3",
                "quote": "Открывает ящик ключом",
                "reason": "Нужен спрятанный ключ",
            },
            {
                "fromId": "action:v3",
                "fromSourceId": "v3",
                "fromQuote": "Открывает ящик ключом",
                "toId": "action:v4",
                "kind": "requires",
                **proof,
            },
        ],
        "outcomes": [
            *[
                {"startId": key, "endId": "action:v4", "status": "shown", **proof}
                for key in ("fact1", "action:v1")
            ],
            {
                "startId": "action:v3",
                "endId": "s1",
                "status": "open",
                "sourceId": "s1",
                "quote": "Вопрос остаётся открытым",
                "reason": "Не назван отправитель",
            },
            {
                "startId": "action:v2",
                "endId": "",
                "status": "unknown",
                "sourceId": "",
                "quote": "",
                "reason": "Нет данных",
            },
        ],
    }


# @verifies REQ-PLT-001
# @verifies REQ-PLT-004
def test_shared_outcome_with_hidden_key_and_unlinked_epilogue() -> None:
    episode = _episode()
    before = deepcopy(episode)
    server = Mock()
    server.chat.return_value = _reply(_answer())
    result = prepare_selection(
        *episode, VERSION, server, Event(), LIMITS, minutes=1, theme="Поиск письма"
    )
    assert result and episode == before
    stage, page = _request(server.chat.call_args.args[0])
    assert stage == "storySelection" and page["goal"] == {
        "minutes": 1,
        "theme": "Поиск письма",
    }
    assert result["importantIds"] == ["fact1"]
    assert result["requiredIds"] == ["action:v1", "action:v3", "action:v4"]
    assert len(result["dependencies"]) == 2
    a, b, c, d = result["outcomes"]
    assert a["endId"] == b["endId"] == "action:v4"
    assert a["prerequisiteIds"] == b["prerequisiteIds"] == ["action:v1", "action:v3"]
    assert c["status"] == "open" and c["sourceId"] == "s1"
    assert d["status"] == "unknown" and not d["endId"]


# @verifies REQ-FACT-007
def test_author_override_preserves_importance_but_cannot_drop_prerequisite() -> None:
    episode = _episode()
    server = Mock()
    server.chat.return_value = _reply(_answer())
    result = prepare_selection(
        *episode,
        VERSION,
        server,
        Event(),
        LIMITS,
        minutes=10,
        include=("action:v2",),
        exclude=("action:v4", "fact1"),
    )
    assert (
        result
        and result["requiredIds"] == ["action:v2"]
        and result["importantIds"] == ["fact1"]
    )
    with pytest.raises(ValueError, match="невозможен.*action:v1"):
        prepare_selection(
            *episode,
            VERSION,
            server,
            Event(),
            LIMITS,
            minutes=1,
            exclude=("action:v1",),
        )


# @verifies REQ-FACT-008
# @verifies REQ-PLT-004
@pytest.mark.parametrize(
    ("field", "pos", "change"),
    [
        ("choices", 0, {"id": "foreign"}),
        ("choices", 0, {"sourceId": "s1"}),
        (
            "dependencies",
            0,
            {
                "fromId": "action:v4",
                "fromSourceId": "v4",
                "fromQuote": "Достаёт письмо",
            },
        ),
        ("dependencies", 0, {"fromSourceId": "v2"}),
        ("dependencies", 0, {"kind": "cause"}),
        ("dependencies", 0, {"quote": "Отдал ключ"}),
        ("outcomes", 2, {"quote": "Кто отправитель?"}),
        ("outcomes", 2, {"sourceId": ""}),
        ("outcomes", 2, {"status": "shown"}),
        ("outcomes", 3, {"endId": "action:v4"}),
    ],
)
def test_bad_proof_rejected_even_on_retry(field: str, pos: int, change: Json) -> None:
    answer = _answer()
    answer[field][pos].update(change)
    server = Mock()
    server.chat.return_value = _reply(answer)
    with pytest.raises(ServerError):
        prepare_selection(*_episode(), VERSION, server, Event(), LIMITS, minutes=2)
    assert server.chat.call_count == 2


# @verifies REQ-PLT-004
@pytest.mark.parametrize(
    ("text", "quote"),
    [
        ("Дверь остаётся открытой.", "Дверь остаётся открытой"),
        ("Вопрос не остался без ответа.", "Вопрос не остался без ответа"),
        ("Вопрос не остался без ответа.", "без ответа"),
        ("Она оставила звонок без ответа.", "Она оставила звонок без ответа"),
        ("Неверно, что вопрос остаётся открытым.", "вопрос остаётся открытым"),
    ],
)
def test_open_requires_positive_full_statement(text: str, quote: str) -> None:
    story, speech, memory = _episode()
    speech["segments"][1]["text"] = text
    memory = assemble(
        VERSION,
        story,
        speech,
        memory["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    outcome = _answer()["outcomes"][2]
    outcome["quote"] = quote
    server = Mock()
    server.chat.return_value = _reply({**EMPTY, "outcomes": [outcome]})
    with pytest.raises(ServerError):
        prepare_selection(story, speech, memory, VERSION, server, Event(), LIMITS)


# @verifies REQ-PLT-001
def test_cause_must_name_source_not_rain_or_consequence_object() -> None:
    story, speech, memory = _episode()
    text = "Из-за дождя закрывает окно и забирает ключ."
    story["events"][3]["text"] = text
    memory = assemble(
        VERSION,
        story,
        speech,
        memory["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    edge = _answer()["dependencies"][0]
    edge.update(kind="cause", quote=text)
    server = Mock()
    server.chat.return_value = _reply({**EMPTY, "dependencies": [edge]})
    with pytest.raises(ServerError):
        prepare_selection(story, speech, memory, VERSION, server, Event(), LIMITS)


# @verifies REQ-PLT-004
@pytest.mark.parametrize("bridge", [False, True])
@pytest.mark.parametrize("initial", ["open", "unknown"])
def test_common_start_reconciles_local_outcomes(bridge: bool, initial: str) -> None:
    story, speech, memory = _episode()
    if bridge:
        for i in range(10, 45):
            story["events"].append(
                {
                    "eventId": f"extra{i}",
                    "segmentIds": [],
                    "text": "Дождь. " * 8,
                    "frames": [{"frameId": f"f{i}", "timeMs": 200 + i}],
                }
            )
    story["events"].append(
        {
            "eventId": "last",
            "text": "Возвращает ящик.",
            "segmentIds": [],
            "frames": [{"frameId": "f90", "timeMs": 300}],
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
    pages = []

    def respond(body: Json) -> Json:
        assert (
            sum(len(m["content"].encode()) for m in body["messages"])
            + len(json.dumps(body["response_format"]))
            <= 12288 - 2048
        )
        _, page = _request(body)
        left = [r["id"] for r in page["left"]]
        ends = [r["id"] for r in page["right"]] or left
        outcomes = []
        if "action:v3" in left:
            if initial == "open" and "s1" in ends:
                outcomes.append(_answer()["outcomes"][2])
            if initial == "unknown" and not page["right"]:
                outcomes.append({**_answer()["outcomes"][3], "startId": "action:v3"})
            if "action:last" in ends:
                pages.append(bool(page["right"]))
                outcomes.append(
                    {
                        "startId": "action:v3",
                        "endId": "action:last",
                        "status": "shown",
                        "sourceId": "last",
                        "quote": "Возвращает ящик",
                        "reason": "Ящик возвращён",
                    }
                )
        return _reply({**EMPTY, "outcomes": outcomes})

    result = prepare_selection(
        story,
        speech,
        memory,
        VERSION,
        Mock(chat=respond),
        Event(),
        _Budget({**_TARGET, "context": 12288}),
    )
    assert pages == [bridge]
    expected = {"shown", "open"} if initial == "open" else {"shown"}
    assert result and {r["status"] for r in result["outcomes"]} == expected


# @verifies REQ-FACT-008
def test_versions_limits_and_cancellation() -> None:
    story, speech, memory = _episode()
    server = Mock()
    stop = Event()
    old = {"facts": memory["facts"]}
    assert prepare_selection(story, speech, old, VERSION, server, stop, LIMITS) is None
    with pytest.raises(ValueError):
        prepare_selection(story, speech, old, VERSION, server, stop, LIMITS, minutes=1)
    with pytest.raises(ValueError):
        prepare_selection(story, speech, memory, "foreign", server, stop, LIMITS)
    with pytest.raises(ValueError):
        prepare_selection(
            story, speech, memory, VERSION, server, stop, LIMITS, include=("s1",)
        )
    for minutes in (0, 11, True):
        with pytest.raises(ValueError):
            prepare_selection(
                story, speech, memory, VERSION, server, stop, LIMITS, minutes=minutes
            )
    with pytest.raises(ContextOverflow):
        prepare_selection(
            story, speech, memory, VERSION, server, stop, LIMITS, theme="А" * 40000
        )
    server.chat.assert_not_called()

    def cancel(body: Json) -> Json:
        stop.set()
        return _reply(EMPTY)

    server.chat.side_effect = cancel
    with pytest.raises(Cancelled):
        prepare_selection(story, speech, memory, VERSION, server, stop, LIMITS)
    assert server.chat.call_count == 1


# @verifies REQ-PLT-001
# @verifies REQ-PLT-004
def test_epilogue_answers_previous_question_without_forcing_every_cause() -> None:
    story, speech, memory = _episode()
    text = "Благодаря письму нашли отправителя."
    story["events"].append(
        {
            "eventId": "last",
            "text": text,
            "segmentIds": [],
            "frames": [{"frameId": "f20", "timeMs": 250}],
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
    answer = _answer()
    answer["choices"] = []
    proof = {"sourceId": "last", "quote": text, "reason": "Отправителя нашли"}
    answer["dependencies"].append(
        {
            "fromId": "action:v4",
            "toId": "action:last",
            "kind": "cause",
            "fromSourceId": "v4",
            "fromQuote": "Достаёт письмо",
            **proof,
        }
    )
    answer["outcomes"].append(
        {"startId": "s1", "endId": "action:last", "status": "shown", **proof}
    )
    server = Mock()
    server.chat.return_value = _reply(answer)
    result = prepare_selection(
        story,
        speech,
        memory,
        VERSION,
        server,
        Event(),
        LIMITS,
        include=("action:last",),
    )
    assert result and result["requiredIds"] == ["action:last"]
    assert result["dependencies"][-1]["kind"] == "cause"
    assert not any(r["status"] == "open" for r in result["outcomes"])
    assert result["outcomes"][-1]["answersId"] == "s1"
    assert result["outcomes"][-1]["questionStartIds"] == ["action:v3"]


# @verifies REQ-PLT-001
# @verifies REQ-FACT-008
def test_distant_bridge_with_full_ids_and_budget() -> None:
    story, speech, memory = _episode()
    facts = []
    for i in range(260):
        facts.append(
            dict(
                memory["facts"][0],
                id=f"fact{i + 1}",
                text="Ищет отправителя письма. " * 5,
            )
        )
    for i in range(5, 351):
        story["events"].append(
            {
                "eventId": f"v{i}",
                "text": "Возвращается к почтовому ящику. " * 4,
                "segmentIds": [],
                "frames": [{"frameId": f"f{i}", "timeMs": 200 + i * 20}],
            }
        )
    memory = assemble(
        VERSION, story, speech, facts, Sources(story, speech, None, {}, None), {}
    )
    seen: list[str] = []

    def respond(body: Json) -> Json:
        _, page = _request(body)
        left = [r["id"] for r in page["left"]]
        right = [r["id"] for r in page["right"]]
        if not right:
            seen.extend(left)
        if "fact1" in left and "action:v350" in right:
            return _reply(
                {
                    **EMPTY,
                    "dependencies": [
                        {
                            "fromId": "fact1",
                            "fromSourceId": "s0",
                            "fromQuote": "кажется, письмо у меня",
                            "toId": "action:v350",
                            "kind": "requires",
                            "sourceId": "v350",
                            "quote": "Возвращается",
                            "reason": "Возобновляет поиск",
                        }
                    ],
                }
            )
        return _reply(EMPTY)

    result = prepare_selection(
        story,
        speech,
        memory,
        VERSION,
        Mock(chat=respond),
        Event(),
        LIMITS,
        include=("action:v350",),
    )
    assert result and result["requiredIds"] == ["action:v350", "fact1"]
    assert len(seen) == len(set(seen)) == 611
