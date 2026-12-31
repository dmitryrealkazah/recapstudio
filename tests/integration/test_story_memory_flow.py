import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.cache.files import Files, publish_new
from backend.generation.dialogue import Json
from backend.generation.draft_evidence import timeline
from backend.generation.fact_draft import generate_draft, validate_draft
from backend.generation.fact_roles import Sources, action_polarity
from backend.generation.facts import generate_facts
from backend.generation.story_memory import assemble, story_slice
from backend.ipc import insight_commands, recheck_commands
from backend.project import Draft, create_project
from tests.integration.test_fact_draft_flow import VERSION, _answer, _request, passage
from tests.integration.test_fact_review_flow import _reply
from tests.integration.test_fact_roles_flow import _claim
from tests.integration.test_facts_flow import _fact, _sources
from tests.integration.test_facts_flow import _reply as facts_reply


# @verifies REQ-FACT-001
# @verifies REQ-PLT-006
@pytest.mark.parametrize("relation", [False, True])
def test_speech_can_finish_before_articulation_reference(relation: bool) -> None:
    story, speech = _sources(1)
    phrase = speech["segments"][0]
    phrase["text"] = (
        "Я знаю, что Виктор — отец Лены." if relation else "Я знаю, что дверь открыта."
    )
    hints = {"speakers": [dict(phrase, basis="direct", faceId="p1", frameIds=["f3"])]}
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _claim("s0", phrase["text"], kind="knowledge", speaker="Я", action="знать")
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
            frame_time=lambda key: int(key[1:]) * 40,
            memory_id=VERSION,
        )
    early = story_slice(memory, 80)
    windows = timeline(story, speech, memory, VERSION, Event())
    assert windows[0][0]["timeMs"] == 80
    for data in (early, windows[0][0]):
        assert "p1" not in str(data) and "f3" not in str(data)
        assert not data["facts"][0]["knowledge"]
    late = story_slice(memory, 120)
    assert late["facts"][0]["knowledge"][0]["characterId"] == "p1"
    assert late["facts"][0]["knowledge"][0]["sinceMs"] == 120
    assert windows[1][0]["timeMs"] == 120
    assert windows[1][0]["facts"] == late["facts"]
    assert late["segments"][0]["speaker"]["frameIds"] == ["f3"]
    assert late["frames"][0]["timeMs"] == 120
    observed: list[tuple[str, int]] = []

    def respond(body: Json) -> Json:
        name, data = _request(body)
        if name in ("plan", "recap"):
            observed.append((name, data["throughMs"]))
            if data["throughMs"] == 80:
                assert data["facts"] == early["facts"]
                assert "f3" not in str(data) and "p1" not in str(data)
            else:
                assert data["facts"] == late["facts"]
            return _reply(
                passage(
                    data,
                    "Слышна речь." if data["throughMs"] == 80 else "Герой знает ответ.",
                )
            )
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=respond)),
    ):
        answer = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    before, after = [p["claims"][0] for p in answer["recap"]]
    assert before["frames"] == [] and before["status"]["knowledge"] == []
    assert before["status"]["participants"]["speaker"]["basis"] == "unknown"
    assert "p1" not in str(before)
    assert after["frames"] == [{"frameId": "f3", "timeMs": 120}]
    assert after["status"]["knowledge"][0]["sinceMs"] == 120
    assert observed == [(name, t) for name in ("plan", "recap") for t in (80, 120)]


# @verifies REQ-FACT-001
# @verifies REQ-FACT-008
def test_late_admission_and_denial_do_not_invent_knowledge() -> None:
    story, speech = _sources(2)
    first, second = speech["segments"]
    first["text"], second["text"] = "Я отец Лены.", "Я не отец Лены."
    hints = {
        "speakers": [
            dict(first, basis="direct", faceId="p1", frameIds=["f3"]),
            dict(second, basis="direct", faceId="p1", frameIds=["f5"]),
        ]
    }
    faces = {
        3: [{"id": "p1", "name": ""}, {"id": "p2", "name": "Лена"}],
        5: [{"id": "p1", "name": ""}],
    }
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply()
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            hints,
            faces=faces,
            frame_time=lambda key: int(key[1:]) * 40,
            memory_id=VERSION,
        )
    windows = timeline(story, speech, memory, VERSION, Event())
    assert [w[0]["timeMs"] for w in windows] == [80, 120, 180, 200]
    for window in windows:
        item = window[0]
        assert item["facts"][0] == story_slice(memory, item["timeMs"])["facts"][-1]
    observed = []

    def respond(body: Json) -> Json:
        name, data = _request(body)
        if name in ("plan", "recap"):
            t = data["throughMs"]
            observed.append((name, t))
            (fact,) = data["facts"]
            assert not fact["knowledge"] and not fact["knownBy"]
            if t in (80, 180):
                assert "relation" not in fact and "previousStatements" not in fact
                assert "p1" not in str(fact)
            else:
                assert (
                    fact["relation"]["holderId"] == fact["relation"]["fromId"] == "p1"
                )
                assert fact["participants"]["speaker"]["frameIds"] == [f"f{t // 40}"]
                if t == 120:
                    assert fact["relation"]["status"] == "admission"
                else:
                    assert (
                        fact["relation"]["status"] == "denial"
                        and fact["relation"]["negated"]
                    )
                    (prior,) = fact["previousStatements"]
                    assert prior["status"] == "admission" and prior["sinceMs"] == 120
            return _reply(
                passage(
                    data,
                    {
                        80: "Слышна речь.",
                        120: "Говорящий признал отцовство.",
                        180: "Звучит опровержение.",
                        200: "Говорящий отрицает отцовство.",
                    }[t],
                )
            )
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=respond)),
    ):
        generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert observed == [
        (name, t) for name in ("plan", "recap") for t in (80, 120, 180, 200)
    ]


# @verifies REQ-FACT-008
def test_late_role_without_knowledge_does_not_create_a_passage() -> None:
    story, speech = _sources(2)
    first, second = speech["segments"]
    first["text"] = "Я вернусь."
    hints = {
        "speakers": [
            dict(first, basis="direct", faceId="p1", frameIds=["f3"]),
            dict(second, basis="unknown", faceId="", frameIds=[]),
        ]
    }
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _claim("s0", first["text"], kind="plan", action="вернуться"),
            _claim("s1", second["text"], state="пауза"),
        )
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            hints,
            faces={3: [{"id": "p1", "name": "Имя"}]},
            frame_time=lambda key: int(key[1:]) * 40,
            memory_id=VERSION,
        )
    (window,) = timeline(story, speech, memory, VERSION, Event())
    assert [r["timeMs"] for r in window] == [80, 180]
    assert "p1" not in str(window[0])

    def respond(body: Json) -> Json:
        name, data = _request(body)
        if name in ("plan", "recap"):
            assert data["throughMs"] == 180
            assert data["events"][0]["roles"]["speaker"][0]["characterId"] == "p1"
            assert data["facts"][0]["participants"]["speaker"]["frameIds"] == ["f3"]
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=respond)),
    ):
        answer = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert len(answer["recap"]) == 1


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    ("phrase", "report"),
    [
        ("Говорят, Анна взяла ключ.", "rumor"),
        ("Анна, говорят, взяла ключ.", "rumor"),
        ("Анну обвиняют в краже.", "accusation"),
        ("Они мне тоже говорят, чтобы я пришёл", None),
        ("Они говорят о погоде", None),
        ("Анна не обвиняла Лену", None),
    ],
)
def test_report_is_not_knowledge_or_any_use_of_the_verb(
    phrase: str, report: str | None
) -> None:
    story, speech = _sources(2)
    speech["segments"][0]["text"] = phrase
    speech["segments"][1]["text"] = "Я слышал это."
    claim = _claim(
        "s1", "Я слышал это.", kind="knowledge", certainty="confirmed", action="слышать"
    )
    claim.update(segmentIds=["s0", "s1"], knownBy=["Я"])
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(claim)
        memory = generate_facts(story, speech, None, Event(), Mock(), memory_id=VERSION)
    (fact,) = memory["facts"]
    assert fact.get("report") == report
    if report:
        assert fact["kind"] == "uncertain" and fact["certainty"] == "reported"
        assert fact["text"] == phrase + " Я слышал это."
        assert not fact["knownBy"] and not fact["knowledge"]
    else:
        assert fact["kind"] == "knowledge" and fact["certainty"] == "confirmed"


# @verifies REQ-FACT-001
def test_parenthetical_report_is_not_confirmation() -> None:
    story, speech = _sources(1)
    phrase = "Анна, говорят, взяла ключ."
    speech["segments"][0]["text"] = phrase
    claim = _claim(
        "s0", "Анна взяла ключ.", action="взять", kind="fact", certainty="confirmed"
    )
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(claim)
        memory = generate_facts(story, speech, None, Event(), Mock(), memory_id=VERSION)
    (fact,) = memory["facts"]
    assert fact["report"] == "rumor" and fact["text"] == phrase
    assert fact["kind"] == "uncertain" and fact["certainty"] == "reported"


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    ("phrase", "action"),
    [
        ("Я не буду вам мешать.", "не мешать"),
        ("Она не стала тебе говорить ничего.", "не говорить"),
        ("Он не мог признаться.", "не признаться"),
    ],
)
def test_negated_auxiliary_does_not_make_infinitive_affirmative(
    phrase: str, action: str
) -> None:
    assert action_polarity(phrase, action) is True
    story, speech = _sources(1)
    speech["segments"][0]["text"] = phrase
    claim = _claim("s0", phrase, action=action, kind="plan")
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(claim)
        memory = generate_facts(story, speech, None, Event(), Mock(), memory_id=VERSION)
    (fact,) = memory["facts"]
    assert fact["roles"]["action"] == action and fact["kind"] == "plan"


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    ("phrase", "action"),
    [
        ("Я не буду вам мешать.", "мешать"),
        ("Она не стала говорить.", "говорить"),
        ("Она не стала тебе говорить ничего.", "говорить"),
        ("Он не мог признаться.", "признаться"),
    ],
)
def test_dropped_auxiliary_negation_is_not_confirmation(
    phrase: str, action: str
) -> None:
    story, speech = _sources(1)
    speech["segments"][0]["text"] = phrase
    claim = _claim(
        "s0",
        phrase.replace(" не ", " "),
        action=action,
        kind="fact",
        certainty="confirmed",
    )
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(claim)
        memory = generate_facts(story, speech, None, Event(), Mock(), memory_id=VERSION)
    (fact,) = memory["facts"]
    assert fact["text"] == phrase
    assert fact["kind"] == fact["certainty"] == "uncertain"
    assert not fact["roles"]["action"] and not fact["knowledge"]


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    ("phrase", "text", "actor", "action", "conflict"),
    [
        ("Анна не брала ключ.", "Анна брала ключ.", "Анна", "брать", True),
        ("Анна брала ключ.", "Анна не брала ключ.", "Анна", "не брать", True),
        ("Анна не брала ключ.", "Анна не брала ключ.", "Анна", "не брать", False),
        ("Не волнуйтесь, мы уберём.", "Мы уберём.", "мы", "убрать", False),
        ("Не волнуйтесь, Анна брала ключ.", "Анна брала ключ.", "Анна", "брать", False),
        (
            "Он не мог признаться, но стал говорить.",
            "Он стал говорить.",
            "",
            "говорить",
            False,
        ),
        (
            "Он не мог признаться и решил говорить.",
            "Он решил говорить.",
            "",
            "говорить",
            False,
        ),
    ],
)
def test_negation_belongs_to_the_action(
    phrase: str, text: str, actor: str, action: str, conflict: bool
) -> None:
    story, speech = _sources(1)
    speech["segments"][0]["text"] = phrase
    claim = _claim(
        "s0", text, actor=actor, action=action, kind="fact", certainty="confirmed"
    )
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(claim)
        memory = generate_facts(story, speech, None, Event(), Mock(), memory_id=VERSION)
    (fact,) = memory["facts"]
    if conflict:
        assert (
            fact["text"] == phrase and fact["kind"] == fact["certainty"] == "uncertain"
        )
        assert not fact["roles"]["action"] and not fact["knowledge"]
    else:
        assert (
            fact["text"] == text
            and fact["kind"] == "fact"
            and fact["certainty"] == "confirmed"
        )


# @verifies REQ-FACT-001
def test_double_negation_does_not_establish_action_polarity() -> None:
    assert action_polarity("Он не мог не признаться.", "признаться") is None


# @verifies REQ-FACT-001
def test_positions_are_per_person_and_keep_earlier_admission() -> None:
    story, speech = _sources(5)
    voices = []
    for seg, (person, text) in zip(
        speech["segments"],
        [
            ("p1", "Я подозреваю, что Виктор — отец Лены."),
            ("p2", "Я отец Лены."),
            ("p1", "Теперь я знаю, что Виктор — отец Лены."),
            ("p3", "Виктор не отец Лены."),
            ("p3", "Завтра я поеду домой."),
        ],
        strict=True,
    ):
        seg["text"] = text
        voices.append(dict(seg, basis="direct", faceId=person, frameIds=["f0"]))
    faces = {
        0: [
            {"id": f"p{i}", "name": name}
            for i, name in enumerate(["Нина", "Виктор", "Нина", "Лена"], 1)
        ]
    }
    hints = {"speakers": voices}
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _claim(
                "s4",
                "Завтра я поеду домой.",
                kind="plan",
                action="поехать",
                time="Завтра",
            )
        )
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            hints,
            faces=faces,
            frame_time=lambda key: int(key[1:]) * 40,
            memory_id=VERSION,
        )
    early = story_slice(memory, 180)
    assert early["factIds"] == ["fact1", "fact2"]
    assert [f["relation"]["status"] for f in early["facts"]] == [
        "suspicion",
        "admission",
    ]
    assert early["facts"][0]["knowledge"] == [
        {"person": "я", "characterId": "p1", "kind": "suspicion", "sinceMs": 80}
    ]
    assert not early["facts"][1]["knowledge"]
    late = story_slice(memory, 480)
    links = [f["relation"] for f in late["facts"][:-1]]
    assert [r["holderId"] for r in links] == ["p1", "p2", "p1", "p3"]
    assert [r["status"] for r in links] == [
        "suspicion",
        "admission",
        "knowledge",
        "denial",
    ]
    assert all((r["fromId"], r["toId"]) == ("p2", "p4") for r in links)
    assert [r["negated"] for r in links] == [False, False, False, True]
    plan = late["facts"][-1]
    assert plan["kind"] == "plan" and plan["revealedMs"] == 480
    assert plan["eventTime"] == {"segmentId": "s4", "text": "Завтра"}
    assert not late["actions"]
    refs = Sources(story, speech, hints, faces, lambda key: int(key[1:]) * 40)
    bad = deepcopy(memory["facts"])
    bad[0]["participants"]["speaker"]["characterId"] = "foreign"
    with pytest.raises(ValueError, match="персонаж"):
        assemble(VERSION, story, speech, bad, refs, faces)


# @verifies REQ-FACT-008
# @verifies REQ-PLT-006
def test_draft_uses_only_released_sources() -> None:
    story, speech = _sources(4)
    speech["segments"][1]["text"] = "Он вернулся."
    speech["segments"][2]["text"] = "Нет связи."
    speech["segments"][3]["text"] = "Поздний ответ."
    story["events"] = [
        {
            "eventId": "late",
            "segmentIds": ["s0", "s3"],
            "text": "Реакция.",
            "frames": [{"frameId": "f99", "timeMs": 400}],
        },
        {
            "eventId": "silent",
            "segmentIds": [],
            "text": "Бросает лист.",
            "frames": [{"frameId": "f100", "timeMs": 450}],
            "roles": {
                "speaker": [],
                "subject": [],
                "addressee": [],
                "actor": [
                    {
                        "sourceId": "f100",
                        "basis": "frame",
                        "faceId": "p7",
                        "name": "",
                        "quote": "",
                        "confirmed": False,
                    }
                ],
            },
        },
    ]
    with patch("backend.generation.facts.connect") as conn:
        chat = conn.return_value.__enter__.return_value.chat
        chat.return_value = facts_reply(
            _claim(
                "s0", speech["segments"][0]["text"], kind="suspicion", state="письмо"
            ),
            _claim("s1", "Он вернулся.", action="вернуться"),
        )
        memory = generate_facts(
            story,
            speech,
            None,
            Event(),
            Mock(),
            memory_id=VERSION,
            faces={100: [{"id": "p7", "name": ""}]},
        )
        chat.assert_called_once()
    before = deepcopy(memory)
    early = story_slice(memory, 399)
    assert early["factIds"] == ["fact1", "fact2"]
    assert all(not f["eventIds"] for f in early["facts"])
    assert [s["segmentId"] for s in early["segments"]] == ["s0", "s1", "s2", "s3"]
    assert not early["frames"] and not early["actionIds"] and not early["events"]
    assert story_slice(memory, 400)["facts"][0]["eventIds"] == ["late"]
    assert story_slice(memory, 450)["actions"][0]["text"] == "Бросает лист."
    seen: set[str] = set()

    def respond(body: Json) -> Json:
        name, data = _request(body)
        raw = body["messages"][1]["content"]
        if name in ("scenes", "sceneText", "threads", "threadText"):
            seen.add(name)
            evidence = {e["eventIds"][0]: e for e in data["eventEvidence"]}
            assert evidence["late"]["roles"]["speaker"][0]["segmentId"] == "s0"
            action = evidence["silent"]["action"]
            assert action["actors"] == evidence["silent"]["roles"]["actor"]
            assert action["actors"][0]["characterId"] == "p7"
            assert action["actors"][0]["basis"] == "frame"
            assert action["id"] == "action:silent" and action["frameIds"] == ["f100"]
            assert action["basis"] == "visual" and action["text"] == "Бросает лист."
        if name in ("plan", "recap", "blocks"):
            item = data["items"][0] if name == "blocks" else data
            if item.get("timeMs", item.get("throughMs")) == 80:
                seen.add(name)
                assert item["facts"][0]["eventIds"] == []
                assert all(
                    key not in raw for key in ("late", "f99", "Поздний", "silent")
                )
            elif name != "blocks":
                assert data["actionIds"] == ["action:silent"]
                assert data["events"][-1]["action"]["eventId"] == "silent"
                assert data["facts"][0]["segmentIds"] == ["s1"]
                assert "Бросает лист." in raw
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect",
        return_value=nullcontext(Mock(chat=respond)),
    ):
        answer = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert seen == {
        "blocks",
        "plan",
        "recap",
        "scenes",
        "sceneText",
        "threads",
        "threadText",
    }
    assert memory == before
    blocks = [b for scene in answer["scenes"] for b in scene["blocks"]]
    assert [(b["factIds"], b["eventIds"], b["throughMs"]) for b in blocks] == [
        (["fact1"], [], 80),
        (["fact2"], ["late", "silent"], 450),
    ]
    assert answer["recap"][-1]["actionIds"] == ["action:silent"]
    answer["recap"][0]["actionIds"] = ["action:silent"]
    with pytest.raises(ValueError):
        validate_draft(answer, VERSION, memory, story, speech, Event())


# @verifies REQ-CAST-012
# @verifies REQ-FACT-001
def test_mention_does_not_assign_a_visible_action_or_knowledge() -> None:
    story, speech = _sources(4)
    texts = [
        "Оля, это моя девушка, ясно? И я её люблю",
        "Оля, Анна заболела.",
        "Говорят, Анна украла ключ.",
        "Анну обвиняют в краже.",
    ]
    for seg, text in zip(speech["segments"], texts, strict=True):
        seg["text"] = text
    faces = {
        1: [{"id": "p1", "name": "Оля"}, {"id": "p3", "name": ""}],
        2: [{"id": "p2", "name": "Анна"}],
    }
    story["events"][0]["roles"] = {
        "speaker": [],
        "actor": [],
        "subject": [],
        "addressee": [
            {
                "sourceId": "s0",
                "faceId": "p1",
                "name": "Оля",
                "quote": "Оля",
                "basis": "phrase",
                "confirmed": False,
            }
        ],
    }
    story["events"].extend(
        [
            {
                "eventId": "charge",
                "segmentIds": ["s2", "s3"],
                "text": "Обвинение.",
                "frames": [{"frameId": "f1", "timeMs": 120}],
            },
            {
                "eventId": "throw",
                "segmentIds": [],
                "text": "Выбрасывает ключ.",
                "frames": [{"frameId": "f1", "timeMs": 120}],
                "roles": {
                    "speaker": [],
                    "subject": [],
                    "addressee": [],
                    "actor": [
                        {
                            "sourceId": "f1",
                            "basis": "frame",
                            "faceId": "p3",
                            "name": "",
                            "quote": "",
                            "confirmed": False,
                        }
                    ],
                },
            },
        ]
    )
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _claim("s0", texts[0], addressee="Оля", state="девушка"),
            _claim("s1", texts[1], addressee="Оля", subject="Анна", state="заболела"),
            _claim(
                "s2",
                texts[2],
                actor="Анна",
                action="украсть",
                kind="fact",
                certainty="confirmed",
            ),
            _claim(
                "s3",
                texts[3],
                subject="Анну",
                action="обвинять",
                kind="fact",
                certainty="confirmed",
            ),
        )
        memory = generate_facts(
            story, speech, None, Event(), Mock(), faces=faces, memory_id=VERSION
        )
    a, b, c, d = memory["facts"]
    assert a["participants"]["addressee"]["basis"] == "unknown"
    assert (
        not a["roles"]["addressee"] and not a["participants"]["subject"]["characterId"]
    )
    index = memory["story"]
    assert index["events"][0]["roles"]["addressee"][0]["basis"] == "unknown"
    assert story["events"][0]["roles"]["addressee"][0]["faceId"] == "p1"
    assert b["participants"]["addressee"]["characterId"] == "p1"
    assert b["participants"]["subject"]["characterId"] == "p2"
    assert c["participants"]["actor"]["characterId"] == "p2"
    assert [c["report"], d["report"]] == ["rumor", "accusation"]
    assert all(
        r["kind"] == "uncertain" and r["certainty"] == "reported" for r in (c, d)
    )
    assert not any(r["knowledge"] for r in memory["facts"])
    (action,) = index["actions"]
    assert action["sourceStartMs"] == 120 and action["revealedMs"] == 380
    assert action["eventTime"] is None
    assert action["id"] == "action:throw" and action["actors"] == [
        {"frameId": "f1", "basis": "frame", "characterId": "p3", "confirmed": False}
    ]
    assert index["frames"][0]["characterIds"] == ["p1", "p3"]
    faces[1][0]["name"] = "Анна"
    assert index["characters"][0] == {"id": "p1", "name": "Оля"}


# @verifies REQ-FACT-008
def test_version_read_and_use_check_the_same_sources(tmp_path: Path) -> None:
    story, speech = _sources(1)
    choice = Mock(
        project=create_project(tmp_path, Draft("Тест", 5)),
        film="film",
        narrative=None,
        question=None,
    )
    choice.scenes.source.key = "source"
    choice.scenes.source.dialogue_id = "d"
    choice.inputs.return_value = recheck_commands.Inputs(
        story, speech, None, None, None
    )
    choice.insight = insight_commands.request({"kind": "facts"}, "generateInsight")
    with patch("backend.generation.facts.connect") as conn:
        conn.return_value.__enter__.return_value.chat.return_value = facts_reply(
            _fact()
        )
        saved = recheck_commands.run(choice, "one", Event(), Mock(), publish_new)
    assert saved["event"] == "insightReady"
    key = saved["insightId"]
    record = next(insight_commands.records(choice, key))
    assert record["answer"]["memoryId"] == key
    assert (
        record["answer"]["story"]["segments"][0]["text"]
        == speech["segments"][0]["text"]
    )
    files = Files(choice.project)
    prefix = insight_commands.prefix(choice, False)
    choice.insight = insight_commands.Request(key, {})
    with patch("backend.ipc.cast_commands.source_key", return_value="film"):
        response = recheck_commands.read(choice)["result"]
    assert isinstance(response, dict) and "memoryId" not in response
    assert story_slice(response, 80)["memoryId"] == key
    choice.insight = insight_commands.request(
        {"kind": "draft", "memoryId": key}, "generateInsight"
    )
    with patch("backend.generation.dialogue.connect") as conn:
        conn.return_value.__enter__.return_value.chat.side_effect = lambda body: _reply(
            _answer(*_request(body))
        )
        draft = recheck_commands.run(choice, "two", Event(), Mock(), publish_new)
    assert draft["event"] == "insightReady"
    reopened = next(insight_commands.records(choice, draft["insightId"]))
    assert reopened["answer"]["storyDigest"] == record["answer"]["storyDigest"]

    def reject(identity: str) -> None:
        with pytest.raises(ValueError):
            next(insight_commands.records(choice, identity))
        with pytest.raises(ValueError):
            insight_commands.dependencies(
                choice, {"kind": "draft", "memoryId": identity}
            )

    story["events"][0]["text"] = "После правки."
    reject(key)
    with pytest.raises(ValueError):
        next(insight_commands.records(choice, draft["insightId"]))
    story["events"][0]["text"] = "Версия хронологии."
    foreign = deepcopy(record)
    foreign["summary"]["insightId"] = VERSION
    foreign["answer"]["memoryId"] = VERSION
    files.put(prefix + VERSION, json.dumps(foreign).encode())
    reject(VERSION)
    record["answer"]["story"]["events"][0]["segmentIds"] = ["foreign"]
    files.put(prefix + key, json.dumps(record).encode())
    reject(key)
