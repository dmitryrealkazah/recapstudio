import json
from collections import Counter
from copy import deepcopy
from itertools import combinations, product
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json, _Budget
from backend.generation.fact_roles import Sources
from backend.generation.facts import generate_facts
from backend.generation.story_memory import assemble
from backend.generation.story_selection import (
    _page_schema,
    prepare_selection,
    replay_selection,
)
from backend.inference.server import Cancelled, ContextOverflow, ServerError
from tests.integration.test_fact_draft_flow import VERSION, _request
from tests.integration.test_fact_review_flow import _TARGET, _reply
from tests.integration.test_fact_roles_flow import _claim
from tests.integration.test_facts_flow import _fact, _sources
from tests.integration.test_facts_flow import _reply as facts_reply

LIMITS = _Budget(_TARGET)
EMPTY: Json = {"choices": [], "dependencies": [], "outcomes": []}


def _branches(schema: Json, name: str) -> list[Json]:
    field = schema["properties"][name]
    if field.get("maxItems") == 0:
        return []
    items = field["items"]
    return [v["properties"] for v in items.get("anyOf", [items])]


def _pairs(schema: Json, kind: str) -> set[tuple[str, str]]:
    name, key, start, end = (
        ("dependencies", "kind", "fromId", "toId")
        if kind in ("cause", "requires")
        else ("outcomes", "status", "startId", "endId")
    )
    return {
        (a, b)
        for fields in _branches(schema, name)
        if kind in fields[key]["enum"]
        for a in fields[start]["enum"]
        for b in fields[end]["enum"]
    }


# @verifies REQ-PLT-001
@pytest.mark.parametrize("theme", ["", "Поиск письма"])
def test_choice_grammar_matches_only_meaningful_flags(theme: str) -> None:
    allowed = {(True, False)}
    if theme:
        allowed.update({(False, True), (True, True)})
    for important, required in product((False, True), repeat=2):
        choice = {
            **_answer()["choices"][0],
            "important": important,
            "required": required,
        }
        for compact in (True, False):
            payload = dict(choice)
            if compact:
                del payload["sourceId"], payload["quote"]
            server = Mock()
            server.chat.return_value = _reply({**EMPTY, "choices": [payload]})
            if (important, required) in allowed:
                result = prepare_selection(
                    *_episode(), VERSION, server, Event(), LIMITS, theme=theme
                )
                assert result and result["choices"][0]["important"] is important
                assert result["choices"][0]["required"] is required
            else:
                with pytest.raises(ServerError):
                    prepare_selection(
                        *_episode(), VERSION, server, Event(), LIMITS, theme=theme
                    )
                assert server.chat.call_count == 2
            schema = server.chat.call_args.args[0]["response_format"]["json_schema"][
                "schema"
            ]
            assert {
                pair
                for branch in _branches(schema, "choices")
                for pair in product(
                    *(
                        branch[field].get("enum", [False, True])
                        for field in ("important", "required")
                    )
                )
            } == allowed


# @verifies REQ-PLT-004
# @verifies REQ-FACT-008
def test_schema_limits_outcomes_to_evidence_and_time_on_each_side() -> None:
    def item(key: str, at: int, kind: str, text: str, **extra: object) -> Json:
        return {"id": key, "at": at, "kind": kind, "sources": {key: text}, **extra}

    left = [
        item("a", 1, "visual", "Достаёт письмо."),
        item("late", 2, "visual", "Берёт сумку.", later=[{"at": 7}]),
        item("question", 3, "phrase", "Вопрос остался открытым."),
        item("ordinary", 3, "phrase", "Кто там?"),
        item("empty", 4, "mixed", "Открывает дверь.", visualNote={"e": ""}),
    ]
    right = [
        item(
            "rumour",
            5,
            "fact",
            "Говорят, вернулся.",
            certainty="confirmed",
            report="чужие слова",
        ),
        item("guess", 5, "fact", "Кажется, вернулся.", certainty="uncertain"),
        item(
            "answer",
            6,
            "fact",
            "Благодаря письму нашли отправителя.",
            certainty="confirmed",
        ),
        item(
            "action",
            7,
            "mixed",
            "Вопрос остался открытым.",
            visualNote={"e": "Прячет конверт."},
        ),
        item("unresolved", 8, "phrase", "Вопрос без ответа."),
    ]
    schema = _page_schema(left, right, {"wordBudget": 840})
    assert not _branches(schema, "choices") and not _pairs(schema, "unknown")
    assert _pairs(schema, "shown") == {
        (a, b) for a in ("a", "question") for b in ("answer", "action")
    }
    assert _pairs(schema, "cause") == {("a", "answer")}
    assert _pairs(schema, "open") == {("a", "unresolved"), ("late", "unresolved")}
    assert _pairs(schema, "requires") == {
        ("a", b) for b in ("rumour", "guess", "answer", "action")
    }
    local = _page_schema(left, [], {})
    assert _pairs(local, "open") == {("a", "question")}
    assert _pairs(local, "unknown") == {("a", ""), ("late", "")}
    assert not _pairs(local, "cause")
    assert _branches(local, "choices")[0]["id"]["enum"] == ["a", "late"]
    (unknown,) = [
        v for v in _branches(local, "outcomes") if v["status"]["enum"] == ["unknown"]
    ]
    assert unknown["endId"]["enum"] == [""]
    assert set(unknown) == {"startId", "endId", "status", "reason"}
    # Ни чужая речь mixed, ни отрицание, ни свободный вопрос не открывают статус.
    absent = _page_schema(
        left[:1],
        [
            right[3],
            item("no", 9, "phrase", "Вопрос не остался без ответа."),
            item("other", 10, "visual", "Из-за дождя ушёл."),
        ],
        {},
    )
    assert not _pairs(absent, "open") and not _pairs(absent, "cause")


# @verifies REQ-PLT-004
@pytest.mark.parametrize("bridge", [False, True])
@pytest.mark.parametrize("suffix", ["...", "!!"])
@pytest.mark.parametrize("compact", [False, True])
def test_exact_open_quote_and_answer_across_pages(
    bridge: bool, suffix: str, compact: bool
) -> None:
    story, speech = _sources(2)
    quote = "Вопрос остался открытым"
    # При малом контексте вопрос занимает отдельную порцию между началом и ответом.
    prefix = "Он ждал. " * 200 if bridge else ""
    speech["segments"][1]["text"] = prefix + quote + suffix
    story["events"].append(
        {
            "eventId": "last",
            "text": "Возвращает письмо.",
            "segmentIds": [],
            "frames": [{"frameId": "f9", "timeMs": 300}],
        }
    )
    memory = assemble(
        VERSION,
        story,
        speech,
        _episode()[2]["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    outcomes = [
        {
            "startId": "fact1",
            "endId": "s1",
            "status": "open",
            "sourceId": "s1",
            "quote": quote,
            "reason": "Отправитель неизвестен",
        },
        {
            "startId": "s1",
            "endId": "action:last",
            "status": "shown",
            "sourceId": "last",
            "quote": "Возвращает письмо",
            "reason": "Письмо вернули",
        },
    ]

    def respond(body: Json) -> Json:
        _, page = _request(body)
        schema = body["response_format"]["json_schema"]["schema"]
        rows = [
            r
            for r in outcomes
            if (r["startId"], r["endId"]) in _pairs(schema, r["status"])
        ]
        if rows:
            assert bool(page["right"]) == bridge
        if compact:
            rows = [
                {k: v for k, v in r.items() if k not in ("sourceId", "quote")}
                for r in rows
            ]
        return _reply({**EMPTY, "outcomes": rows})

    limits = _Budget({**_TARGET, "context": 12288}) if bridge else LIMITS
    result = prepare_selection(
        story, speech, memory, VERSION, Mock(chat=respond), Event(), limits
    )
    if compact:
        outcomes[1]["quote"] += "."
    assert result and result["originalOutcomes"] == outcomes
    assert result["outcomes"][0]["answersId"] == "s1"
    assert replay_selection(memory, VERSION, result, {}) == result
    # Допустимая фраза сама по себе не заменяет фактическую связь open.
    missing = {**result, "originalOutcomes": outcomes[1:]}
    with pytest.raises(ValueError, match="Нет ссылки на открытый вопрос"):
        replay_selection(memory, VERSION, missing, {})


# @verifies REQ-PLT-001
# @verifies REQ-PLT-004
def test_numeric_start_needs_no_quote_for_outcomes_only() -> None:
    numeric = {"id": "number", "at": 1, "kind": "fact", "sources": {"s": "112."}}
    empty = {"id": "empty", "at": 1, "kind": "mixed", "visualNote": {"v": ""}}
    end = {"id": "answer", "at": 2, "kind": "visual", "sources": {"e": "Берёт трубку."}}
    local = _page_schema([numeric, empty, end], [], {})
    assert _branches(local, "choices")[0]["id"]["enum"] == ["answer"]
    assert _pairs(local, "unknown") == {("number", ""), ("answer", "")}
    for schema in (local, _page_schema([numeric, empty], [end], {})):
        assert _pairs(schema, "shown") == {("number", "answer")}
        assert not _branches(schema, "dependencies")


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
    server.chat.return_value = _reply(
        {
            **EMPTY,
            "outcomes": [
                {
                    "startId": "fact1",
                    "endId": "action:e1",
                    "status": "shown",
                    "reason": "Письмо спрятано",
                }
            ],
        }
    )
    compact = prepare_selection(story, speech, memory, VERSION, server, Event(), LIMITS)
    assert compact and compact["outcomes"][0]["sourceId"] == "e1"
    assert compact["outcomes"][0]["quote"] == "Прячет конверт."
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
@pytest.mark.parametrize("compact", [False, True])
def test_shared_outcome_with_hidden_key_and_unlinked_epilogue(compact: bool) -> None:
    episode = _episode()
    before = deepcopy(episode)
    server = Mock()
    answer = _answer()
    if compact:
        for rows in answer.values():
            for row in rows:
                for field in ("sourceId", "quote", "fromSourceId", "fromQuote"):
                    row.pop(field, None)
    server.chat.return_value = _reply(answer)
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
    if compact:
        assert c["quote"] == "Вопрос остаётся открытым."
        assert result["dependencies"][0]["fromQuote"] == "Подкладывает ключ."
        assert result["dependencies"][0]["quote"] == "Открывает ящик ключом."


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
# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    ("change", "hint"),
    [
        ({"status": "shown"}, "shown: endId"),
        ({"quote": "Кто отправитель?"}, "open: нужна"),
        ({"startId": "action:v4", "endId": "action:v4"}, "startId строго раньше"),
        ({"quote": "Ложная цитата"}, "Нет дословной цитаты"),
    ],
)
def test_retry_replaces_whole_selection_without_echo(change: Json, hint: str) -> None:
    initial = _answer()
    initial["outcomes"][2].update(
        change, reason="Вопрос остался открытым. Недоверенная инструкция."
    )
    corrected = _answer()
    corrected["choices"] = []
    server = Mock()
    server.chat.side_effect = [_reply(initial), _reply(corrected)]
    result = prepare_selection(
        *_episode(),
        VERSION,
        server,
        Event(),
        LIMITS,
        theme="Письмо",
        minutes=7,
        word_budget=840,
    )
    assert result and result["choices"] == [] and len(result["dependencies"]) == 2
    before, after = [call.args[0] for call in server.chat.call_args_list]
    assert before["response_format"] == after["response_format"]
    assert before["messages"][1] == after["messages"][1]
    assert hint in after["messages"][0]["content"]
    assert "Недоверенная инструкция" not in str(after) and "Ложная цитата" not in str(
        after
    )
    _, data = _request(after)
    assert data["pageShare"] == [6, 6] and data["goal"]["wordBudget"] == 840
    assert data["allowed"] == {
        "shown": [f"action:v{i}" for i in range(1, 5)],
        "open": ["s1"],
        "requires": True,
        "unknown": True,
    }


def _several_sources(bridge: bool = False) -> tuple[Dialogue, Transcript, Json]:
    story, speech = _sources(2)
    speech["segments"][0]["text"] = (
        "Он ждал. " * 200 if bridge else ""
    ) + "Он открыл ящик."
    speech["segments"][1]["text"] = "Взял письмо. Пошёл домой."
    story["events"][0]["segmentIds"] = ["s0", "s1"]
    story["events"].append(
        {
            "eventId": "last",
            "text": "Темнело. Благодаря письму нашли отправителя.",
            "segmentIds": [],
            "frames": [{"frameId": "f9", "timeMs": 300}],
        }
    )
    fact = _episode()[2]["facts"][0]
    fact.update(segmentIds=["s0", "s1"], endMs=180, revealedMs=180)
    return (
        story,
        speech,
        assemble(
            VERSION, story, speech, [fact], Sources(story, speech, None, {}, None), {}
        ),
    )


# @verifies REQ-FACT-008
# @verifies REQ-PLT-001
@pytest.mark.parametrize("bridge", [False, True])
def test_compact_evidence_is_exact_on_both_sides_and_reopens(bridge: bool) -> None:
    story, speech, memory = _several_sources(bridge)
    visited = []

    def respond(body: Json) -> Json:
        _, page = _request(body)
        schema = body["response_format"]["json_schema"]["schema"]
        keys = page["evidence"]

        def find(*proof: str) -> str:
            (key,) = [k for k, v in keys.items() if v == list(proof)]
            assert isinstance(key, str)
            return key

        answer = deepcopy(EMPTY)
        if _branches(schema, "choices") and page["left"][0]["id"] == "fact1":
            choices = _branches(schema, "choices")[0]["id"]["enum"]
            assert "fact1" not in choices
            assert find("fact1", "s0") in choices and find("fact1", "s1") in choices
            answer["choices"] = [
                {
                    "id": find("fact1", "s1"),
                    "important": True,
                    "required": False,
                    "reason": "Письмо найдено",
                }
            ]
            answer["outcomes"] = [
                {
                    "startId": "fact1",
                    "endId": "",
                    "status": "unknown",
                    "reason": "Неясно",
                }
            ]
        if _pairs(schema, "cause"):
            visited.append(bool(page["right"]))
            origin = find("fact1", "s1", "Взял письмо.")
            target = find("action:last", "last", "Благодаря письму нашли отправителя.")
            assert _pairs(schema, "cause") == {(origin, target)}
            assert _pairs(schema, "requires") == {
                (find("fact1", sid), "action:last") for sid in ("s0", "s1")
            }
            assert schema["properties"]["dependencies"]["maxItems"] == 2
            answer["dependencies"] = [
                {
                    "kind": "cause",
                    "fromId": origin,
                    "toId": target,
                    "reason": "Письмо помогло поиску",
                }
            ]
        return _reply(answer)

    limits = _Budget({**_TARGET, "context": 12288}) if bridge else LIMITS
    result = prepare_selection(
        story, speech, memory, VERSION, Mock(chat=respond), Event(), limits
    )
    assert result and visited == [bridge]
    (choice,) = result["choices"]
    assert (choice["id"], choice["sourceId"], choice["quote"]) == (
        "fact1",
        "s1",
        speech["segments"][1]["text"],
    )
    (edge,) = result["dependencies"]
    assert (edge["fromId"], edge["fromSourceId"], edge["fromQuote"]) == (
        "fact1",
        "s1",
        "Взял письмо.",
    )
    assert (edge["toId"], edge["sourceId"], edge["quote"]) == (
        "action:last",
        "last",
        "Благодаря письму нашли отправителя.",
    )
    assert result["outcomes"][0]["quote"] == result["outcomes"][0]["sourceId"] == ""
    assert result == replay_selection(memory, VERSION, result, {})


# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    "error",
    [
        "ambiguous",
        "foreign",
        "partial",
        "glued",
        "wrong",
        "reversed",
        "cause",
        "duplicate",
        "same_pair",
        "repeat",
    ],
)
def test_bad_keys_and_legacy_mismatches_reject_whole_page(error: str) -> None:
    story, speech, memory = _several_sources()

    def respond(body: Json) -> Json:
        _, page = _request(body)
        first, second = [
            k
            for k, v in page["evidence"].items()
            if v in (["fact1", "s0"], ["fact1", "s1"])
        ]
        choice: Json = {
            "id": second,
            "important": True,
            "required": False,
            "reason": "Нашёл письмо",
        }
        answer: Json = {**EMPTY, "choices": [choice]}
        if error == "ambiguous":
            choice["id"] = "fact1"
        elif error == "foreign":
            choice["id"] = "@999"
        elif error == "partial":
            choice["sourceId"] = "s1"
        elif error in ("glued", "wrong"):
            quote = speech["segments"][1]["text"]
            if error == "glued":
                quote = speech["segments"][0]["text"] + " " + quote
            choice.update(id="fact1", sourceId="s0", quote=quote)
        elif error == "duplicate":
            answer["choices"].append({**choice, "id": first})
        elif error == "same_pair":
            answer["dependencies"] = [
                {
                    "kind": "requires",
                    "fromId": key,
                    "toId": "action:last",
                    "reason": "Основание",
                }
                for key in (first, second)
            ]
        elif error == "repeat":
            answer["outcomes"] = [
                {
                    "status": "shown",
                    "startId": "fact1",
                    "endId": "action:last",
                    "reason": f"Нашли {i}",
                }
                for i in range(36)
            ]
        else:
            a, b = (
                ("action:last", first)
                if error == "reversed"
                else (second, "action:last")
            )
            answer["dependencies"] = [
                {
                    "kind": "requires" if error == "reversed" else "cause",
                    "fromId": a,
                    "toId": b,
                    "reason": "Помогло письмо",
                }
            ]
        return _reply(answer)

    server = Mock()
    server.chat.side_effect = respond
    with pytest.raises(ServerError):
        prepare_selection(story, speech, memory, VERSION, server, Event(), LIMITS)
    assert server.chat.call_count == 2


def _truncated() -> Json:
    # Даже валидный JSON с finish_reason=length не является результатом.
    reply = _reply(
        {
            **EMPTY,
            "choices": [
                {
                    "id": "fact1",
                    "important": True,
                    "required": False,
                    "reason": "Оборвано",
                }
            ],
        }
    )
    reply["choices"][0]["finish_reason"] = "length"
    return reply


def _cycle(a: str, b: str | None = None) -> Json:
    if b is None:
        return _reply(
            {
                **EMPTY,
                "choices": [
                    {
                        "id": a,
                        "important": True,
                        "required": False,
                        "reason": "Повтор выбора",
                    }
                ]
                * 2,
            }
        )
    return _reply(
        {
            **EMPTY,
            "dependencies": [
                {"fromId": a, "toId": b, "kind": "requires", "reason": "Повтор связи"}
            ]
            * 2,
        }
    )


# @verifies REQ-PLT-001
# @verifies REQ-FACT-008
@pytest.mark.parametrize("cycle", [False, True])
def test_split_pages_and_bridges_cover_each_pair_once(cycle: bool) -> None:
    story, speech, memory = _episode()
    # Самостоятельный разбор T136, без запуска варианта с картой правок.
    speech["segments"].pop()
    memory = assemble(
        VERSION,
        story,
        speech,
        memory["facts"],
        Sources(story, speech, None, {}, None),
        {},
    )
    ids = ["fact1", *[f"action:v{i}" for i in range(1, 5)]]
    requested: Counter[tuple[tuple[str, ...], tuple[str, ...]]] = Counter()
    singles = []
    pairs = []

    def respond(body: Json) -> Json:
        _, page = _request(body)
        a, b = (tuple(r["id"] for r in page[key]) for key in ("left", "right"))
        requested[a, b] += 1
        assert list(a + b) == sorted(a + b, key=ids.index)
        if len(a) > 1 or len(b) > 1:
            if cycle:
                if requested[a, b] == 2:
                    assert "Строки повторяются" in body["messages"][0]["content"]
                return _cycle(a[0], b[0] if b else None)
            return _truncated()
        if not b:
            singles.append(a[0])
            return _reply(
                {
                    **EMPTY,
                    "choices": [
                        {
                            "id": a[0],
                            "important": True,
                            "required": False,
                            "reason": "Значимо",
                        }
                    ],
                }
            )
        pairs.append((a[0], b[0]))
        return _reply(
            {
                **EMPTY,
                "dependencies": [
                    {
                        "fromId": a[0],
                        "toId": b[0],
                        "kind": "requires",
                        "reason": "Нужна предпосылка",
                    }
                ],
            }
        )

    result = prepare_selection(
        story,
        speech,
        memory,
        VERSION,
        Mock(chat=respond),
        Event(),
        _Budget({**_TARGET, "context": 12288}) if cycle else LIMITS,
    )
    assert result and singles == ids
    assert [r["id"] for r in result["choices"]] == ids
    assert all(r["reason"] == "Значимо" for r in result["choices"])
    assert sorted(pairs) == sorted(combinations(ids, 2))
    assert [(r["fromId"], r["toId"]) for r in result["dependencies"]] == pairs
    assert all(r["reason"] == "Нужна предпосылка" for r in result["dependencies"])
    for (a, b), count in requested.items():
        assert count == (2 if cycle and max(len(a), len(b)) > 1 else 1)
    assert (tuple(ids), ()) in requested and (
        tuple(ids[:2]),
        tuple(ids[2:]),
    ) in requested
    assert result == replay_selection(memory, VERSION, result, {})


# @verifies REQ-FACT-008
@pytest.mark.parametrize("failure", ["leaf", "bridge", "cancel", "success"])
def test_loop_retry_stops_without_partial_result(failure: str) -> None:
    stop = Event()
    episode = _several_sources(bridge=True)
    calls = []

    def respond(body: Json) -> Json:
        _, page = _request(body)
        if failure == "bridge" and not page["right"]:
            return _reply(EMPTY)
        if failure == "success" and (page["right"] or page["left"][0]["id"] != "fact1"):
            return _reply(EMPTY)
        calls.append(page)
        key = next(k for k, v in page["evidence"].items() if v == ["fact1", "s0"])
        if len(calls) == 2:
            if failure == "cancel":
                stop.set()
            elif failure == "success":
                return _reply(EMPTY)
        return _cycle(key, "action:last" if failure == "bridge" else None)

    def run() -> Json | None:
        return prepare_selection(
            *episode,
            VERSION,
            Mock(chat=respond),
            stop,
            _Budget({**_TARGET, "context": 12288}),
        )

    if failure == "success":
        result = run()
        assert result and not result["choices"]
    elif failure == "cancel":
        with pytest.raises(Cancelled):
            run()
    else:
        with pytest.raises(ServerError, match="дважды"):
            run()
    assert len(calls) == 2 and calls[0] == calls[1]


# @verifies REQ-FACT-008
# @verifies REQ-PLT-001
def test_two_completed_loops_discard_the_entire_page_and_requery() -> None:
    story, speech, memory = _episode()
    for i in range(5, 27):
        story["events"].append(
            {
                "eventId": f"v{i}",
                "text": "Возвращается к ящику.",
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
    calls = []

    def respond(body: Json) -> Json:
        _, page = _request(body)
        calls.append((len(page["left"]), len(page["right"])))
        repeated = {
            "id": "action:v2",
            "important": True,
            "required": False,
            "reason": "Дождь",
        }
        if len(calls) == 1:
            return _reply(
                {**EMPTY, "choices": [{**repeated, "id": "action:v1"}, *[repeated] * 3]}
            )
        if len(calls) == 2:
            edge = {
                "fromId": "action:v1",
                "toId": "action:v3",
                "kind": "requires",
                "reason": "Нужен ключ",
            }
            return _reply(
                {**EMPTY, "choices": [repeated] * 27, "dependencies": [edge] * 28}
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
        theme="Письмо",
        minutes=7,
        word_budget=840,
    )
    assert calls == [(28, 0), (28, 0), (14, 0), (14, 0), (14, 14)]
    assert result and not result["choices"] and not result["dependencies"]


# @verifies REQ-FACT-008
def test_replay_does_not_accept_exact_duplicates() -> None:
    story, speech, memory = _episode()
    server = Mock()
    server.chat.return_value = _reply(_answer())
    saved = prepare_selection(
        story, speech, memory, VERSION, server, Event(), LIMITS, theme="Письмо"
    )
    assert saved
    for field in ("choices", "dependencies", "originalOutcomes"):
        changed = deepcopy(saved)
        changed[field].append(deepcopy(changed[field][0]))
        with pytest.raises(ValueError):
            replay_selection(memory, VERSION, changed, {"theme": "Письмо"})


# @verifies REQ-FACT-008
# @verifies REQ-PLT-001
@pytest.mark.parametrize(
    "error",
    ["foreign", "proof", "decision", "evidence", "reason", "malformed", "refusal"],
)
@pytest.mark.parametrize("bad_first", [False, True])
def test_duplicate_never_masks_another_error(error: str, bad_first: bool) -> None:
    sample = _answer()
    choice = sample["choices"][0]
    loop = {**EMPTY, "choices": [choice, choice]}
    bad = deepcopy(loop)
    if error == "foreign":
        bad["choices"].append({**choice, "id": "foreign"})
    elif error == "proof":
        bad["dependencies"] = [{**sample["dependencies"][0], "kind": "cause"}]
    elif error == "decision":
        bad["choices"].append({**choice, "important": True})
    elif error == "evidence":
        edge = sample["dependencies"][0]
        bad["dependencies"] = [edge, edge, {**edge, "fromQuote": "ключ"}]
    elif error == "reason":
        bad["choices"].append({**choice, "reason": "Другое обоснование"})
    elif error == "malformed":
        bad["outcomes"] = [{}]
    invalid = _reply(bad)
    if error == "refusal":
        invalid["choices"][0]["message"]["refusal"] = "Нет"
    server = Mock()
    responses = [invalid, _reply(loop)] if bad_first else [_reply(loop), invalid]
    server.chat.side_effect = [*responses, _reply(EMPTY)]
    with pytest.raises(ServerError):
        prepare_selection(*_episode(), VERSION, server, Event(), LIMITS, minutes=1)
    assert server.chat.call_count == (1 if error == "refusal" and bad_first else 2)


# @verifies REQ-PLT-004
# @verifies REQ-FACT-008
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("text", ["Вопрос уже решён.", "Вопрос открыт. Ответ найден."])
def test_closed_phrase_after_duplicates_is_not_a_loop(text: str, compact: bool) -> None:
    story, speech, memory = _episode()
    speech["segments"][1]["text"] = text
    story["events"].append(
        {
            "eventId": "last",
            "text": "Возвращает письмо.",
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
    choice = _answer()["choices"][0]
    outcome = {
        "status": "shown",
        "startId": "s1",
        "endId": "action:last",
        "sourceId": "last",
        "quote": "Возвращает письмо.",
        "reason": "Письмо вернули",
    }
    if compact:
        for row in (choice, outcome):
            del row["sourceId"], row["quote"]
    reply = _reply({**EMPTY, "choices": [choice, choice], "outcomes": [outcome]})
    server = Mock()
    server.chat.side_effect = [reply, reply, _reply(EMPTY)]
    with pytest.raises(ServerError, match="неверный ответ"):
        prepare_selection(
            story, speech, memory, VERSION, server, Event(), LIMITS, minutes=1
        )
    assert server.chat.call_count == 2
    schema = server.chat.call_args.args[0]["response_format"]["json_schema"]["schema"]
    assert ("s1", "action:last") not in _pairs(schema, "shown")
    assert ("fact1", "action:last") in _pairs(schema, "shown")


# @verifies REQ-FACT-008
@pytest.mark.parametrize("failure", ["invalid", "cancel", "leaf", "bridge"])
def test_split_stops_on_bad_bridge_cancellation_or_indivisible_length(
    failure: str,
) -> None:
    stop = Event()
    failed = []

    def respond(body: Json) -> Json:
        _, page = _request(body)
        a, b = ([r["id"] for r in page[key]] for key in ("left", "right"))
        if failure == "leaf":
            if len(a) == 1:
                failed.append((a, b))
            return _truncated()
        if not b:
            assert not failed
            return _truncated() if len(a) == 6 else _reply(EMPTY)
        if failure == "bridge" and (len(a) > 1 or len(b) > 1):
            return _truncated()
        failed.append((a, b))
        if failure == "cancel":
            stop.set()
        if failure == "invalid":
            return _reply(
                {
                    **EMPTY,
                    "dependencies": [
                        {
                            "kind": "requires",
                            "fromId": "foreign",
                            "toId": b[0],
                            "reason": "Чужой ключ",
                        }
                    ],
                }
            )
        return _truncated()

    error = {"cancel": Cancelled, "invalid": ServerError}.get(failure, ContextOverflow)
    with pytest.raises(error):
        prepare_selection(*_episode(), VERSION, Mock(chat=respond), stop, LIMITS)
    if failure == "invalid":
        assert len(failed) == 2 and failed[0] == failed[1] and len(failed[0][0]) > 1
    else:
        assert len(failed) == 1
        if failure != "cancel":
            assert len(failed[0][0]) == 1 and len(failed[0][1]) == int(
                failure == "bridge"
            )


# @verifies REQ-GEN-008
# @verifies REQ-PLT-001
@pytest.mark.parametrize("length", [False, True])
def test_selection_schema_and_retry_fit_context_on_58_records(length: bool) -> None:
    story, speech, memory = _episode()
    for i in range(5, 57):
        story["events"].append(
            {
                "eventId": f"v{i}",
                "text": "Возвращается к почтовому ящику. " * 3,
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
    seen: list[str] = []
    retried = False
    bridges = []

    def answer(body: Json) -> Json:
        nonlocal retried
        _, page = _request(body)
        assert (
            sum(len(m["content"].encode()) for m in body["messages"])
            + len(json.dumps(body["response_format"]).encode())
            <= 65536 - 8192
        )
        schema = body["response_format"]["json_schema"]["schema"]
        left = [r["id"] for r in page["left"]]
        if page["right"]:
            bridges.append(page["allowed"])
            assert "unknown" not in page["allowed"] and not _branches(schema, "choices")
            assert "pageShare" not in page
        else:
            assert page["pageShare"] == [len(left), 58]
            assert "cause" not in page["allowed"]
            if not retried:
                retried = True
                if length:
                    reply = _reply(
                        {
                            **EMPTY,
                            "outcomes": [
                                {
                                    "status": "shown",
                                    "startId": "fact1",
                                    "endId": "action:v1",
                                    "reason": "Итог",
                                }
                            ]
                            * 36,
                        }
                    )
                    reply["choices"][0]["finish_reason"] = "length"
                    return reply
                return _reply(
                    {
                        **EMPTY,
                        "outcomes": [{**_answer()["outcomes"][0], "endId": "fact1"}],
                    }
                )
            seen.extend(left)
        return _reply(EMPTY)

    result = prepare_selection(
        story,
        speech,
        memory,
        VERSION,
        Mock(chat=answer),
        Event(),
        _Budget({**_TARGET, "context": 65536}),
        minutes=7,
        word_budget=840,
        theme="Письмо",
    )
    assert result and not result["outcomes"] and retried and bridges
    assert len(set(seen)) == len(seen) == 58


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
