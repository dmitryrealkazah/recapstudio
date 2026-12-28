import json
from contextlib import nullcontext
from copy import deepcopy
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json
from backend.generation.draft_evidence import timeline
from backend.generation.fact_draft import _relation_slices, generate_draft
from backend.generation.fact_review import generate_review
from backend.generation.facts import generate_facts
from backend.inference.local_api import Target
from backend.inference.server import Cancelled, ContextOverflow

_TARGET: Target = {
    "baseUrl": "http://localhost:9000/v1",
    "model": "test",
    "reasoning": "off",
    "context": 65536,
}
_ROLES = {
    "speaker": "Анна",
    "addressee": "Иван",
    "actor": "",
    "subject": "",
    "action": "сообщить",
    "state": "",
}


def _inputs(count: int = 2) -> tuple[Dialogue, Transcript, Json, Json]:
    story: Dialogue = {
        "dialogueId": "d",
        "transcriptId": "t",
        "lines": [],
        "events": [],
    }
    speech: Transcript = {
        "bundleId": "b",
        "revision": "r",
        "transcriptId": "t",
        "title": "Тест",
        "streamIndex": 0,
        "segments": [],
    }
    memory: Json = {"facts": []}
    analysis: Json = {"scenes": []}
    for i in range(1, count + 1):
        key, segment = f"e{i}", f"s{i}"
        speech["segments"].append(
            {
                "segmentId": segment,
                "startMs": i * 100,
                "endMs": i * 100 + 80,
                "text": f"Фраза {i}",
            }
        )
        story["events"].append(
            {"eventId": key, "segmentIds": [segment], "text": f"Событие {i}"}
        )
        analysis["scenes"].append({"blocks": [{"eventIds": [key]}]})
        memory["facts"].append(
            {
                "id": f"f{i}",
                "text": f"Свидетельство {i}",
                "kind": "fact",
                "important": True,
                "startMs": i * 100,
                "endMs": i * 100 + 80,
                "knownBy": ["Анна"],
                "segmentIds": [segment],
                "eventIds": [key],
                "roles": _ROLES,
            }
        )
    return story, speech, analysis, memory


def _reply(data: Json) -> Json:
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]
    }


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    ("text", "actor", "action"),
    [
        ("Сегодня отец пришёл.", "отец", "прийти"),
        ("А отец пришёл.", "отец", "прийти"),
        ("Тут мать ушла.", "мать", "уйти"),
    ],
)
def test_kin_acting_is_not_a_relationship(text: str, actor: str, action: str) -> None:
    story, speech, _, _ = _inputs(1)
    speech["segments"][0]["text"] = text
    result = {
        "facts": [
            {
                "text": text,
                "kind": "fact",
                "knownBy": [],
                "important": True,
                "segmentIds": ["s1"],
                "roles": {
                    **dict.fromkeys(_ROLES, ""),
                    "actor": actor,
                    "action": action,
                },
                "evidence": {
                    "speaker": "s1",
                    "actor": "s1",
                    "subject": "",
                    "addressee": "",
                    "time": "",
                    "certainty": "confirmed",
                },
            }
        ]
    }
    server = Mock()
    server.chat.return_value = _reply(result)
    with patch("backend.generation.facts.connect", return_value=nullcontext(server)):
        (fact,) = generate_facts(story, speech, _TARGET, Event(), Mock())["facts"]
    assert fact["kind"] == "fact" and "relation" not in fact
    assert fact["roles"]["actor"] == actor and fact["roles"]["action"] == action


def _family() -> tuple[Dialogue, Transcript, Json, Json]:
    phrases = [
        ("P1", "Я подозреваю, что Виктор — отец Лены."),
        ("P2", "Я отец Лены."),
        ("P1", "Теперь я знаю, что Виктор — отец Лены."),
        ("P4", "Я узнала, что Виктор — отец Лены."),
        ("P1", "Виктор не отец Лены."),
        ("P4", "Я всё ещё верю, что Виктор — отец Лены."),
    ]
    story, speech, analysis, _ = _inputs(len(phrases))
    voices = []
    for seg, (person, text) in zip(speech["segments"], phrases, strict=True):
        seg["text"] = text
        voices.append(dict(seg, basis="direct", faceId=person, frameIds=["f0"]))
    faces = {
        0: [
            {"id": f"P{i}", "name": name}
            for i, name in enumerate(["Игорь", "Виктор", "Лена", "Ольга"], 1)
        ]
    }
    original = deepcopy(faces)

    def chat(body: Json) -> Json:
        raw = body["messages"][1]["content"]
        assert "Игорь" not in raw and "Ольга" not in raw and "P1" not in raw
        return _reply(
            {
                "facts": [
                    {
                        "text": "Виктор — отец Лены.",
                        "kind": "fact",
                        "knownBy": ["Виктор"],
                        "important": True,
                        "segmentIds": ["s1"],
                        "roles": {**dict.fromkeys(_ROLES, ""), "state": "отец Лены"},
                        "evidence": {
                            "speaker": "s1",
                            "actor": "",
                            "subject": "",
                            "addressee": "",
                            "time": "",
                            "certainty": "confirmed",
                        },
                    }
                ]
            }
        )

    with patch(
        "backend.generation.facts.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        memory = generate_facts(
            story, speech, _TARGET, Event(), Mock(), {"speakers": voices}, faces=faces
        )
    assert faces == original
    faces[0][1]["name"] = "Другое имя"
    return story, speech, analysis, memory


# @verifies REQ-FACT-001
# @verifies REQ-FACT-007
def test_family_reports_are_not_proof_or_shared_knowledge() -> None:
    story, speech, analysis, memory = _family()
    facts = memory["facts"]
    assert [
        (f["relation"]["status"], f["relation"]["holderId"], f["revealedMs"])
        for f in facts
    ] == [
        ("suspicion", "P1", 180),
        ("admission", "P2", 280),
        ("knowledge", "P1", 380),
        ("knowledge", "P4", 480),
        ("denial", "P1", 580),
        ("belief", "P4", 680),
    ]
    assert all(
        f["relation"]["fromId"] == "P2" and f["relation"]["toId"] == "P3" for f in facts
    )
    assert [f["relation"]["negated"] for f in facts] == [False] * 4 + [True, False]
    assert [k["characterId"] for f in facts for k in f["knowledge"]] == [
        "P1",
        "P1",
        "P4",
        "P4",
    ]
    for scene, person, verb, kind, expected in [
        (1, "Игорь", "подозревает", "suspicion", "confirmed"),
        (1, "Игорь", "заподозрил", "suspicion", "uncertain"),
        (1, "Игорь", "узнал", "knowledge", "uncertain"),
        (2, "Игорь", "узнал", "knowledge", "uncertain"),
        (2, "Виктор", "признался", "fact", "confirmed"),
        (3, "Ольга", "узнала", "knowledge", "uncertain"),
        (3, "Игорь", "узнал", "knowledge", "uncertain"),
        (3, "Игорь", "знает", "knowledge", "confirmed"),
        (4, "Ольга", "узнала", "knowledge", "confirmed"),
        (4, "Игорь", "знает", "knowledge", "confirmed"),
        (4, "Игорь", "узнал", "knowledge", "uncertain"),
        (5, "Игорь", "знает", "knowledge", "uncertain"),
        (5, "Ольга", "знает", "knowledge", "confirmed"),
        (5, "Игорь", "отрицает", "fact", "confirmed"),
        (6, "Ольга", "всё ещё верит", "belief", "confirmed"),
    ]:
        sentence = f"{person} {verb}, что Виктор — отец Лены."
        narrative = {"recap": [{"sceneIds": [scene], "text": sentence}]}
        server = Mock()
        server.chat.side_effect = [
            _reply(
                {
                    "rows": [
                        {
                            "n": 1,
                            "scene": scene,
                            "kind": kind,
                            "claim": sentence,
                            "roles": {**dict.fromkeys(_ROLES, ""), "actor": person},
                        }
                    ]
                }
            ),
            _reply({"rows": [{"n": 1, "refs": [1], "status": "confirmed"}]}),
        ]
        with patch(
            "backend.generation.dialogue.connect", return_value=nullcontext(server)
        ):
            row = generate_review(
                story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
            )["rows"][0]
        assert row["status"] == expected, row
        assert f"s{scene}" in row["segmentIds"]
        assert all(int(i[1:]) <= scene for i in row["segmentIds"])
        assert "P2 → P3" in row["reason"]
        pool = json.loads(server.chat.call_args.args[0]["messages"][1]["content"])[
            "facts"
        ]
        assert (
            len(pool) == scene and pool[-1]["relation"] == facts[scene - 1]["relation"]
        )


# @verifies REQ-FACT-007
def test_review_does_not_accept_later_relation_as_a_paragraph_source() -> None:
    story, speech, analysis, memory = _family()
    narrative = {
        "recap": [{"sceneIds": [1], "text": "Игорь знает.", "factIds": ["fact3"]}]
    }
    with (
        patch("backend.generation.dialogue.connect") as connect,
        pytest.raises(ValueError, match="не раскрытый"),
    ):
        generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )
    connect.assert_not_called()


# @verifies REQ-FACT-007
# @verifies REQ-FACT-008
def test_each_relation_statement_has_its_own_draft_cut() -> None:
    story, speech, _, memory = _family()
    # Вся беседа — одно событие, но его ещё нет в ранних срезах.
    story["events"] = [
        {
            "eventId": "e1",
            "segmentIds": [s["segmentId"] for s in speech["segments"]],
            "text": "Полный разговор.",
        }
    ]
    for row in memory["facts"]:
        row["eventIds"] = ["e1"]
    seen = []

    def chat(body: Json) -> Json:
        name = body["response_format"]["json_schema"]["name"]
        data = json.loads(body["messages"][1]["content"])
        if name == "blocks":
            assert len(data["items"]) == 1
            item = data["items"][0]
            assert item["facts"][0]["eventIds"] == (
                ["e1"] if item["timeMs"] == 680 else []
            )
            return _reply({"ends": [1]})
        if name == "scenes":
            return _reply({"join": False, "ends": [1, 6]})
        if name == "sceneText":
            return _reply({"title": "Дом", "summary": "Разговор", "importance": "high"})
        if name == "threads":
            return _reply({"threads": [{"sceneIds": [1, 2]}], "links": []})
        if name == "boundaries":
            return _reply({"ends": [1, 2]})
        if name == "threadText":
            return _reply(
                {
                    "threads": [{"title": "Разговор", "text": "Разговор дома."}],
                    "links": [],
                }
            )
        (fact,) = data["facts"]
        assert fact["eventIds"] == (["e1"] if data["throughMs"] == 680 else [])
        seen.append((name, fact["relation"]["status"]))
        assert "holderName" not in fact
        assert all(
            k["sinceMs"] < data["throughMs"] for k in fact.get("previousStatements", [])
        )
        if fact["relation"]["status"] == "belief":
            assert {k["holderId"]: k["status"] for k in fact["previousStatements"]} == {
                "P1": "denial",
                "P2": "admission",
                "P4": "knowledge",
            }
        return _reply({"text": fact["text"]})

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        draft = generate_draft(story, speech, memory, {}, Event(), Mock(), "version")
    assert seen == [
        (stage, f["relation"]["status"])
        for stage in ("plan", "recap")
        for f in memory["facts"]
    ]
    assert [p["factIds"] for p in draft["recap"]] == [[f"fact{i}"] for i in range(1, 7)]
    assert draft["recap"][0]["sceneIds"] == [1] and draft["recap"][1]["sceneIds"] == [2]
    text = "Игорь подозревает, что Виктор — отец Лены."
    narrative = {"recap": [{**draft["recap"][0], "text": text}]}
    server = Mock()
    server.chat.side_effect = [
        _reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "scene": 1,
                        "kind": "suspicion",
                        "claim": text,
                        "roles": {**dict.fromkeys(_ROLES, ""), "actor": "Игорь"},
                    }
                ]
            }
        ),
        _reply({"rows": [{"n": 1, "refs": [1], "status": "confirmed"}]}),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        (row,) = generate_review(
            story, speech, draft, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert row["status"] == "confirmed" and row["factIds"] == ["fact1"]
    assert (
        row["sceneIds"] == [1] and row["segmentIds"] == ["s1"] and not row["eventIds"]
    )
    pool = json.loads(server.chat.call_args.args[0]["messages"][1]["content"])["facts"]
    assert len(pool) == 1 and pool[0]["sceneIds"] == [1]


# @verifies REQ-FACT-008
@pytest.mark.parametrize("reverse", [False, True])
def test_simultaneous_positions_stay_ambiguous_across_draft_cuts(reverse: bool) -> None:
    story, speech, _, memory = _family()
    speech["segments"][2]["endMs"] = 580
    fact = memory["facts"][2]
    fact.update(endMs=580, revealedMs=580)
    fact["knowledge"][0]["sinceMs"] = 580
    if reverse:
        memory["facts"].reverse()
    windows = timeline(story, speech, memory, "version", Event())
    slices = _relation_slices(windows)
    for key in ("fact3", "fact5"):
        assert all(r["sinceMs"] < 580 for r in slices[key]["previousStatements"])
    previous = [
        r for r in slices["fact6"]["previousStatements"] if r["holderId"] == "P1"
    ]
    assert {r["status"] for r in previous} == {"knowledge", "denial"}
    assert all(r["ambiguous"] and r["sinceMs"] == 580 for r in previous)


# @verifies REQ-FACT-002
# @verifies REQ-FACT-007
def test_basalt_literal_warnings_with_inflected_recipients() -> None:
    story, speech, analysis, memory = _inputs()
    analysis["scenes"] = [{"blocks": [s["blocks"][0] for s in analysis["scenes"]]}]
    extracted = []
    for n, (name, form, topic, message) in enumerate(
        (
            ("Анна", "Анну", "визит", "Пётр предупредил Анну о визите."),
            ("Виктор", "Виктора", "отъезд", "Пётр предупредил Виктора об отъезде."),
        ),
        1,
    ):
        roles = {
            **_ROLES,
            "speaker": "Пётр",
            "addressee": name,
            "action": "предупредить",
            "subject": topic,
        }
        memory["facts"][n - 1].update(text=message, roles=roles, certainty="confirmed")
        extracted.append(
            {
                "n": n,
                "scene": 1,
                "kind": "fact",
                "claim": message[:-1],
                "roles": {**roles, "addressee": form},
            }
        )
    narrative = {
        "recap": [
            {"sceneIds": [1], "text": " ".join(f["text"] for f in memory["facts"])}
        ]
    }
    server = Mock()
    server.chat.side_effect = [
        _reply({"rows": extracted}),
        _reply({"rows": [{"n": n, "refs": [], "status": "uncertain"} for n in (1, 2)]}),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        rows = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert [(r["status"], r["factIds"], r["correction"]) for r in rows] == [
        ("confirmed", ["f1"], ""),
        ("confirmed", ["f2"], ""),
    ]


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    ("sentence", "missing"),
    [
        ("Пётр предупредил Анну о визите.", False),
        ("Пётр предупредил Анну о визите?", True),
        ("Пётр не предупредил Анну о визите.", True),
    ],
)
def test_literal_coverage_keeps_polarity_and_question(
    sentence: str, missing: bool
) -> None:
    story, speech, analysis, memory = _inputs(1)
    roles = {
        **_ROLES,
        "speaker": "Пётр",
        "addressee": "Анна",
        "action": "предупредить",
        "subject": "визит",
    }
    # Слабая привязка оставляет даже дословную цитату без подтверждения.
    memory["facts"][0].update(text="Пётр предупредил Анну о визите.", roles=roles)
    if not missing:
        memory["facts"][0]["participants"] = {
            "speaker": {"basis": "profile", "segmentId": "s1"}
        }
    narrative = {"recap": [{"sceneIds": [1], "text": sentence}]}
    server = Mock()
    server.chat.side_effect = [
        _reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "scene": 1,
                        "kind": "fact",
                        "claim": "ПЕТР предупредил Анну о визите",
                        "roles": {**roles, "addressee": "Анну"},
                    }
                ]
            }
        ),
        _reply({"rows": [{"n": 1, "refs": [1], "status": "confirmed"}]}),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        checked, *possible = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert checked["status"] == "uncertain" and not checked["correction"]
    assert [r["status"] for r in possible] == (["missing"] if missing else [])


# @verifies REQ-FACT-002
# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    ("sentence", "statement"),
    [
        (
            "Пётр не предупредил Анну о визите, а Виктор уехал.",
            "Пётр предупредил Анну о визите",
        ),
        (
            "Виктор уехал, а Пётр предупредил Анну о визите?",
            "Пётр предупредил Анну о визите",
        ),
        (
            "Неясно, предупредил ли Пётр Анну о визите, а Виктор уехал.",
            "Предупредил Пётр Анну о визите",
        ),
        (
            "Неясно, предупредил ли Пётр Анну о визите, а Виктор уехал.",
            "Пётр предупредил Анну о визите",
        ),
        (
            "Пётр не предупредил Анну о визите или Пётр предупредил Анну о визите, а Виктор уехал.",
            "Пётр предупредил Анну о визите",
        ),
    ],
)
def test_lost_marker_only_invalidates_the_affected_claim(
    sentence: str, statement: str
) -> None:
    story, speech, analysis, memory = _inputs()
    analysis["scenes"] = [{"blocks": [s["blocks"][0] for s in analysis["scenes"]]}]
    warning = {
        **_ROLES,
        "speaker": "Пётр",
        "addressee": "Анна",
        "action": "предупредить",
        "subject": "визит",
    }
    departure = {**dict.fromkeys(_ROLES, ""), "actor": "Виктор", "action": "уехать"}
    memory["facts"][0].update(
        text=statement + ".", roles=warning, certainty="confirmed"
    )
    memory["facts"][1].update(
        text="Виктор уехал.", roles=departure, certainty="confirmed"
    )
    narrative = {"recap": [{"sceneIds": [1], "text": sentence}]}
    server = Mock()
    server.chat.side_effect = [
        _reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "scene": 1,
                        "kind": "fact",
                        "claim": statement,
                        "roles": {**warning, "addressee": "Анну"},
                    },
                    {
                        "n": 1,
                        "scene": 1,
                        "kind": "fact",
                        "claim": "Виктор уехал",
                        "roles": departure,
                    },
                ]
            }
        ),
        _reply(
            {"rows": [{"n": i, "refs": [i], "status": "confirmed"} for i in (1, 2)]}
        ),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        first, second, missing = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert first["status"] == "uncertain" and not first["correction"]
    assert "отрицание или вопрос" in first["reason"]
    assert second["status"] == "confirmed" and second["factIds"] == ["f2"]
    assert missing["status"] == "missing" and missing["factIds"] == ["f1"]


# @verifies REQ-FACT-007
def test_single_sentence_schema_and_retry_keep_one_number_for_both_claims() -> None:
    story, speech, analysis, memory = _inputs(22)
    for f in memory["facts"]:
        f["important"] = False
    narrative = {
        "recap": [
            {
                "sceneIds": [21, 22],
                "text": "Женщина предложила сказать первой и спросила, догадался ли он о чём-то.",
            }
        ]
    }
    parts = [
        "Женщина предложила сказать первой.",
        "Женщина спросила, догадался ли он о чём-то.",
    ]
    attempts = 0

    def chat(body: Json) -> Json:
        nonlocal attempts
        data = json.loads(body["messages"][1]["content"])
        if "sentences" in data:
            attempts += 1
            assert data["sentences"][0]["scenes"] == [21, 22]
            schema = body["response_format"]["json_schema"]["schema"]
            assert schema["properties"]["rows"]["items"]["properties"]["n"] == {
                "type": "integer",
                "enum": [1],
            }
            # Первый ответ нарушает схему. Нельзя молча переписать его номера.
            return _reply(
                {
                    "rows": [
                        {
                            "n": i if attempts == 1 else 1,
                            "scene": 21,
                            "kind": "fact",
                            "claim": text,
                            "roles": _ROLES,
                        }
                        for i, text in enumerate(parts, 1)
                    ]
                }
            )
        assert [c["n"] for c in data["claims"]] == [1, 2]
        return _reply(
            {"rows": [{"n": n, "refs": [], "status": "uncertain"} for n in (1, 2)]}
        )

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        rows = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert attempts == 2
    assert [(r["sentence"], r["claim"]) for r in rows] == [(1, text) for text in parts]


# @verifies REQ-FACT-003
# @verifies REQ-FACT-007
@pytest.mark.parametrize("case", ["linked", "other_block", "unrevealed", "omitted"])
@pytest.mark.parametrize("literal", [False, True])
def test_quote_in_previous_scene_of_paragraph_is_not_proof_of_knowledge(
    case: str,
    literal: bool,
) -> None:
    story, speech, analysis, memory = _inputs()
    for i, scene in enumerate(analysis["scenes"], 1):
        scene["blocks"][0].update(throughMs=100 * i + 80, factIds=[f"f{i}"])
    fact, other = memory["facts"]
    fact.update(
        kind="uncertain",
        certainty="uncertain",
        roles={},
        knownBy=[],
        text="Он открыл записку. Его сестра стала директором школы.",
        revealedMs=380 if case == "unrevealed" else 180,
    )
    other["important"] = False
    ids = [2] if case == "other_block" else [1, 2]
    text = (
        "Антон понял, что его сестра стала директором школы."
        if case != "omitted"
        else "Антон понял, что пора уйти."
    )
    if literal:
        fact["text"] = "Его сестра стала директором школы."
        if case != "omitted":
            text = fact["text"]
    narrative = {
        "recap": [
            {
                "sceneIds": ids,
                "blockIds": ids,
                "throughMs": 280,
                "factIds": [f"f{i}" for i in ids],
                "text": text,
            }
        ]
    }
    roles = {**dict.fromkeys(_ROLES, ""), "actor": "Антон", "action": "понять"}
    if literal:
        roles = {
            **dict.fromkeys(_ROLES, ""),
            "subject": "сестра",
            "state": "директор школы",
        }
    server = Mock()
    server.chat.side_effect = [
        _reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "scene": 2,
                        "kind": "fact" if literal else "knowledge",
                        "claim": text,
                        "roles": roles,
                    }
                ]
            }
        ),
        _reply({"rows": [{"n": 1, "status": "uncertain", "refs": []}]}),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        checked, *possible = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert checked["status"] == "uncertain" and not checked["correction"]
    if case == "linked":
        assert not possible
        assert checked["factIds"] == ["f1"] and checked["segmentIds"] == ["s1"]
    else:
        # Дословный повтор из другого блока виден как кандидат, но не
        # засчитывается за упоминание в выбранном абзаце.
        assert checked["factIds"] == (
            ["f1"] if literal and case == "other_block" else []
        )
        (missing,) = possible
        assert missing["status"] == "missing" and missing["factIds"] == ["f1"]
        assert not missing["correction"]


# @verifies REQ-FACT-003
# @verifies REQ-FACT-007
@pytest.mark.parametrize("same_scene", [False, True])
def test_literal_from_different_episode_remains_missing(same_scene: bool) -> None:
    story, speech, analysis, memory = _inputs()
    if same_scene:
        analysis["scenes"] = [{"blocks": [s["blocks"][0] for s in analysis["scenes"]]}]
    scene = 1 if same_scene else 2
    text = "Анна сообщила Ивану о визите."
    memory["facts"][0]["text"] = text
    memory["facts"][1]["important"] = False
    narrative = {"recap": [{"sceneIds": [scene], "blockIds": [2], "text": text}]}
    server = Mock()
    server.chat.side_effect = [
        _reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "scene": scene,
                        "kind": "fact",
                        "claim": text,
                        "roles": _ROLES,
                    }
                ]
            }
        ),
        _reply({"rows": [{"n": 1, "status": "confirmed", "refs": [1]}]}),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        checked, missing = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert checked["status"] == "uncertain" and not checked["correction"]
    assert missing["status"] == "missing" and missing["factIds"] == ["f1"]


# @verifies REQ-FACT-007
def test_short_quote_covers_only_the_mentioned_uncertain_source() -> None:
    story, speech, analysis, memory = _inputs(1)
    text = "Анна ушла домой."
    source = memory["facts"][0]
    source.update(
        kind="uncertain",
        certainty="uncertain",
        text="Кто-то сказал, что Анна ушла домой, но я не видела.",
        roles={},
    )
    memory["facts"].append(
        {**source, "id": "f2", "text": "Возможно, Анна ушла на работу."}
    )
    roles = {**dict.fromkeys(_ROLES, ""), "actor": "Анна", "action": "уйти"}
    server = Mock()
    server.chat.side_effect = [
        _reply(
            {
                "rows": [
                    {"n": 1, "scene": 1, "kind": "fact", "claim": text, "roles": roles}
                ]
            }
        ),
        _reply({"rows": [{"n": 1, "status": "uncertain", "refs": []}]}),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        checked, missing = generate_review(
            story,
            speech,
            analysis,
            {"recap": [{"sceneIds": [1], "text": text}]},
            memory,
            _TARGET,
            Event(),
            Mock(),
        )["rows"]
    assert checked["status"] == "uncertain" and checked["factIds"] == ["f1"]
    assert missing["status"] == "missing" and missing["factIds"] == ["f2"]
    assert not checked["correction"] and not missing["correction"]


# @verifies REQ-FACT-002
# @verifies REQ-FACT-007
@pytest.mark.parametrize("split", [False, True])
def test_one_sentence_two_topics_and_reversed_threat(split: bool) -> None:
    story, speech, analysis, memory = _inputs(3)
    analysis["scenes"] = [
        {
            "title": "Поздняя разгадка",
            "blocks": [s["blocks"][0] for s in analysis["scenes"]],
        }
    ]
    visit, departure, threat = memory["facts"]
    warning = {**_ROLES, "action": "предупредить", "subject": "визит"}
    visit.update(roles=warning, text="Анна предупредила Ивана о визите.")
    departure.update(
        roles={**warning, "addressee": "Семён", "subject": "отъезд"},
        text="Анна предупредила Семёна об отъезде.",
    )
    direction = {
        **_ROLES,
        "speaker": "",
        "actor": "Алла",
        "action": "угрожать",
        "addressee": "Оле",
    }
    threat.update(
        roles=direction,
        text="Алла угрожала Оле.",
        participants={
            "actor": {"basis": "phrase", "segmentId": "s3", "characterId": "P1"},
            "addressee": {"basis": "phrase", "segmentId": "s3", "characterId": "P2"},
        },
    )
    narrative = {
        "recap": [
            {
                "sceneIds": [1],
                "text": "Анна предупредила Ивана о визите, а Оля угрожала Алле.",
            }
        ]
    }

    def chat(body: Json) -> Json:
        data = json.loads(body["messages"][1]["content"])
        if "sentences" in data:
            assert "facts" not in data and "Алла угрожала" not in str(data)
            assert data["sentences"][0]["scenes"] == [1]
            assert "Поздняя разгадка" not in str(data)
            return _reply(
                {
                    "rows": [
                        {
                            "n": 1,
                            "scene": 1,
                            "kind": "fact",
                            "claim": "О визите Анна предупредила Ивана.",
                            "roles": warning,
                        },
                        {
                            "n": 1,
                            "scene": 1,
                            "kind": "fact",
                            "claim": "Оля угрожала Алле.",
                            "roles": {
                                **direction,
                                "actor": "Оля",
                                "speaker": "Оля",
                                "addressee": "Алла",
                                "subject": "Алла",
                            },
                        },
                    ]
                }
            )
        if split and len(data["facts"]) > 1:
            raise ContextOverflow("Малый бюджет")
        # Обе предварительные оценки ложные, в первом наборе лишняя ссылка.
        rows = []
        for n, status in enumerate(("conflict", "confirmed"), 1):
            refs = [
                f["n"]
                for f in data["facts"]
                if (f["text"] == threat["text"]) == (n == 2)
            ]
            rows.append(
                {"n": n, "status": status if refs else "uncertain", "refs": refs}
            )
        return _reply({"rows": rows})

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        first, second, omitted = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert first["sentence"] == second["sentence"] == 1
    assert first["status"] == "confirmed" and first["correction"] == ""
    assert first["factIds"] == ["f1"] and first["segmentIds"] == ["s1"]
    assert second["status"] == "conflict" and second["correction"] == threat["text"]
    assert all(
        v in second["reason"]
        for v in ("Алла", "Оля", "исполнитель", "адресат", "P1", "P2")
    )
    assert second["segmentIds"] == ["s3"] and second["eventIds"] == ["e3"]
    assert omitted["status"] == "missing" and omitted["factIds"] == ["f2"]


# @verifies REQ-FACT-003
# @verifies REQ-FACT-007
def test_block_cut_reveal_then_knowledge_and_uncertain_omission() -> None:
    story, speech, analysis, memory = _inputs(3)
    memory["memoryId"] = "m"
    blocks = [
        dict(s["blocks"][0], throughMs=n * 100 + 80)
        for n, s in enumerate(analysis["scenes"], 1)
    ]
    analysis["scenes"] = [{"title": "Секрет раскрыт", "blocks": blocks}]
    knowledge, late, other = memory["facts"]
    roles = {
        **dict.fromkeys(_ROLES, ""),
        "actor": "Анна",
        "action": "знать",
        "subject": "тайна",
    }
    knowledge.update(
        kind="knowledge",
        text="Анна знает тайну.",
        roles=roles,
        knowledge=[
            {"person": "Анна", "kind": "knowledge", "characterId": "p1", "sinceMs": 380}
        ],
    )
    late.update(
        kind="uncertain",
        certainty="uncertain",
        text="Возможно, ключ пропал.",
        revealedMs=380,
    )
    other.update(important=False)
    narrative = {
        "recap": [
            {
                "sceneIds": [1],
                "blockIds": [i],
                "memoryId": "m",
                "throughMs": i * 100 + 80,
                "text": knowledge["text"],
            }
            for i in (2, 3)
        ]
    }
    seen = []

    def chat(body: Json) -> Json:
        data = json.loads(body["messages"][1]["content"])
        if "sentences" in data:
            assert "Секрет раскрыт" not in str(data)
            return _reply(
                {
                    "rows": [
                        {
                            "n": i,
                            "scene": 1,
                            "kind": "knowledge",
                            "claim": knowledge["text"],
                            "roles": roles,
                        }
                        for i in (1, 2)
                    ]
                }
            )
        seen.append(data["facts"])
        return _reply({"rows": [{"n": 1, "refs": [1], "status": "confirmed"}]})

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        early, now, missing = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert (
        len(seen[0]) == 1 and not seen[0][0]["knownBy"] and not seen[0][0]["knowledge"]
    )
    assert seen[1][0]["knownBy"] == ["Анна"] and late["text"] in str(seen[1])
    assert early["status"] == "uncertain" and "380" not in early["reason"]
    assert now["status"] == "confirmed" and "380" in now["reason"]
    assert missing["status"] == "missing" and missing["factIds"] == ["f2"]
    assert missing["segmentIds"] == ["s2"] and missing["correction"] == ""
    assert "Не подтверждено" in missing["reason"]


# @verifies REQ-FACT-003
@pytest.mark.parametrize("swap", ["event", "block", "memory", "fact"])
def test_review_rejects_foreign_source_before_requests(swap: str) -> None:
    story, speech, analysis, memory = _inputs()
    memory["memoryId"] = "m"
    paragraph: Json = {
        "sceneIds": [1],
        "blockIds": [1],
        "memoryId": "m",
        "text": "Начало.",
    }
    if swap == "event":
        memory["facts"][0]["eventIds"] = ["e2"]
    elif swap == "block":
        paragraph["blockIds"] = [2]
    elif swap == "fact":
        paragraph["factIds"] = ["foreign"]
    else:
        paragraph["memoryId"] = "foreign"
    with (
        patch("backend.generation.dialogue.connect") as connect,
        pytest.raises(ValueError),
    ):
        generate_review(
            story,
            speech,
            analysis,
            {"recap": [paragraph]},
            memory,
            _TARGET,
            Event(),
            Mock(),
        )
    connect.assert_not_called()


# @verifies REQ-FACT-007
def test_review_checks_claims_and_joins_real_sources() -> None:
    story, speech, analysis, memory = _inputs()
    memory["facts"][0]["text"] = "Анна сообщила Ивану."
    darkness = {**dict.fromkeys(_ROLES, ""), "state": "стемнело", "subject": "за окном"}
    memory["facts"].extend(
        [
            {
                **memory["facts"][0],
                "id": "f3",
                "text": "За окном стемнело.",
                "roles": darkness,
            },
            {**memory["facts"][1], "id": "f4", "important": False},
        ]
    )
    narrative = {
        "recap": [
            {"sceneIds": [1], "text": "Иван сообщил Анне, и стемнело. Он ушёл."},
            {"sceneIds": [2], "text": "Он вернулся?"},
        ]
    }
    inputs = story, speech, analysis, narrative, memory
    before = deepcopy(inputs)

    def chat(body: Json) -> Json:
        data = json.loads(body["messages"][1]["content"])
        if "sentences" in data:
            assert "facts" not in data and len(data["sentences"]) == 3
            return _reply(
                {
                    "rows": [
                        {
                            "n": 1,
                            "scene": 1,
                            "kind": "fact",
                            "claim": "Иван сообщил Анне.",
                            "roles": {**_ROLES, "speaker": "Иван", "addressee": "Анна"},
                        },
                        {
                            "n": 1,
                            "scene": 1,
                            "kind": "fact",
                            "claim": "Стемнело.",
                            "roles": darkness,
                        },
                        {
                            "n": 2,
                            "scene": 1,
                            "kind": "fact",
                            "claim": "Он ушёл.",
                            "roles": _ROLES,
                        },
                        {
                            "n": 3,
                            "scene": 2,
                            "kind": "fact",
                            "claim": "Он вернулся?",
                            "roles": _ROLES,
                        },
                    ]
                }
            )
        if len(data["claims"]) == 3:
            assert [f["text"] for f in data["facts"]] == [
                "Анна сообщила Ивану.",
                "За окном стемнело.",
            ]
            refs = [[1], [2], []]
        else:
            assert data["claims"][0]["claim"] == "Он вернулся?"
            refs = [[]]
        return _reply(
            {
                "rows": [
                    {
                        "n": i,
                        "status": "confirmed" if r else "uncertain",
                        "refs": r,
                    }
                    for i, r in enumerate(refs, 1)
                ]
            }
        )

    server = Mock(chat=chat)
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        rows = generate_review(*inputs, _TARGET, Event(), Mock())["rows"]
    assert inputs == before
    assert [(r["paragraph"], r["sentence"], r["status"]) for r in rows] == [
        (1, 1, "conflict"),
        (1, 1, "confirmed"),
        (1, 2, "uncertain"),
        (2, 1, "uncertain"),
        (0, 0, "missing"),
    ]
    assert rows[0]["correction"] == "Анна сообщила Ивану."
    assert "говорящий" in rows[0]["reason"] and "адресат" in rows[0]["reason"]
    assert rows[1]["text"] == rows[0]["text"]
    for key, ref in (
        ("factIds", "f2"),
        ("segmentIds", "s2"),
        ("eventIds", "e2"),
        ("sceneIds", 2),
    ):
        assert rows[-1][key] == [ref]


# @verifies REQ-FACT-007
def test_large_review_batches_and_splits_memory_without_losing_tail() -> None:
    story, speech, analysis, memory = _inputs(578)
    search = {
        **dict.fromkeys(_ROLES, ""),
        "action": "искать",
        "actor": "герой",
        "subject": "дом",
    }
    tail = "Герой вечером опять долго искал свой старый дом."
    memory["facts"][-1].update(text=tail, roles=search)
    seen_tail: list[list[int]] = []
    blocks = [s["blocks"][0] for s in analysis["scenes"]]
    analysis["scenes"] = [{"blocks": blocks[i * 42 : (i + 1) * 42]} for i in range(14)]
    narrative = {
        "recap": [
            {
                "sceneIds": [i],
                "text": " ".join(
                    ["Вечером герой опять долго искал свой старый дом."] * 9
                ),
            }
            for i in range(1, 15)
        ]
    }

    def chat(body: Json) -> Json:
        assert (
            sum(len(m["content"].encode()) for m in body["messages"])
            + len(json.dumps(body["response_format"]))
            <= 65536 - 8192
        )
        data = json.loads(body["messages"][1]["content"])
        if "sentences" in data:
            return _reply(
                {
                    "rows": [
                        {
                            "n": s["n"],
                            "scene": s["paragraph"],
                            "kind": "fact",
                            "claim": s["text"],
                            "roles": search,
                        }
                        for s in data["sentences"]
                    ]
                }
            )
        refs = [f["n"] for f in data["facts"] if f["text"] == tail]
        if refs:
            seen_tail.extend(c["sceneIds"] for c in data["claims"])
        return _reply(
            {
                "rows": [
                    {
                        "n": c["n"],
                        "status": "confirmed" if refs else "uncertain",
                        "refs": refs,
                    }
                    for c in data["claims"]
                ]
            }
        )

    server = Mock(chat=Mock(side_effect=chat))
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        rows = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert len(rows) == 126 + 577
    assert seen_tail == [[14]] * 9
    assert rows[125]["status"] == "confirmed"
    assert rows[125]["segmentIds"] == ["s578"]
    assert server.chat.call_count < 126


# @verifies REQ-FACT-007
@pytest.mark.parametrize("early_scene", [0, 1])
def test_early_knowledge_and_omitted_confession_in_one_sentence(
    early_scene: int,
) -> None:
    story, speech, analysis, memory = _inputs()
    early, late = memory["facts"]
    early.update(kind="suspicion", text="Анна подозревала Ивана.", important=False)
    late.update(text="Иван признался в краже.")
    narrative = {
        "recap": [
            {
                "sceneIds": [1, 2],
                "text": "Сначала Анна знала о краже Ивана, а позже они поговорили.",
            }
        ]
    }

    def chat(body: Json) -> Json:
        data = json.loads(body["messages"][1]["content"])
        if "sentences" in data:
            return _reply(
                {
                    "rows": [
                        {
                            "n": 1,
                            "scene": early_scene,
                            "kind": "knowledge",
                            "claim": "Анна знала о краже.",
                            "roles": _ROLES,
                        },
                        {
                            "n": 1,
                            "scene": 2,
                            "kind": "fact",
                            "claim": "Они поговорили.",
                            "roles": _ROLES,
                        },
                    ]
                }
            )
        (claim,) = data["claims"]
        first = claim["claim"].startswith("Анна")
        assert [f["text"] for f in data["facts"]] == (
            [early["text"]] if first else [early["text"], late["text"]]
        )
        return _reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "refs": [1 if first else 2],
                        "status": "confirmed" if first else "uncertain",
                    }
                ]
            }
        )

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        rows = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert [(r["status"], r["sceneIds"], r["factIds"]) for r in rows] == [
        ("uncertain", [1], ["f1"]),
        ("uncertain", [2], ["f2"]),
        ("missing", [2], ["f2"]),
    ]
    assert rows[-1]["claim"] == late["text"]


# @verifies REQ-FACT-007
@pytest.mark.parametrize("split", [False, True])
def test_knowledge_and_coverage_with_two_events_in_one_scene(split: bool) -> None:
    story, speech, analysis, memory = _inputs()
    analysis["scenes"] = [{"blocks": [{"eventIds": ["e1", "e2"]}]}]
    early, late = memory["facts"]
    early.update(kind="suspicion", text="Анна подозревала Ивана.", important=False)
    late.update(text="Позже Иван признался в краже.")
    memory["facts"].append(
        {
            **late,
            "id": "f3",
            "kind": "uncertain",
            "text": "Возможно, была и вторая кража.",
        }
    )
    narrative = {
        "recap": [
            {
                "sceneIds": [1],
                "text": "Анна знала о краже с самого начала. Потом Иван признался.",
            }
        ]
    }

    def chat(body: Json) -> Json:
        data = json.loads(body["messages"][1]["content"])
        if "sentences" in data:
            return _reply(
                {
                    "rows": [
                        {
                            "n": s["n"],
                            "scene": 1,
                            "kind": "knowledge" if s["n"] == 1 else "fact",
                            "claim": s["text"],
                            "roles": _ROLES,
                        }
                        for s in data["sentences"]
                    ]
                }
            )
        assert len(data["claims"]) == 2
        if split and len(data["facts"]) > 1:
            raise ContextOverflow("Малый бюджет")
        # Модель ошибочно считает позднее признание доказательством раннего знания.
        refs = [f["n"] for f in data["facts"] if f["text"] != early["text"]]
        return _reply(
            {
                "rows": [
                    {
                        "n": n,
                        "status": "confirmed" if refs else "uncertain",
                        "refs": refs,
                    }
                    for n in (1, 2)
                ]
            }
        )

    server = Mock(chat=Mock(side_effect=chat))
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        rows = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert [(r["status"], r["factIds"]) for r in rows] == [
        ("uncertain", ["f2", "f3"]),
        ("confirmed", ["f2", "f3"]),
        ("missing", ["f3"]),
    ]
    assert "момент" in rows[0]["reason"]
    assert "Не подтверждено: «Возможно, была и вторая кража.»" in rows[1]["reason"]
    assert memory["facts"][-1]["kind"] == "uncertain"
    assert rows[0]["correction"] == ""
    if not split:
        assert server.chat.call_count == 2


# @verifies REQ-FACT-007
@pytest.mark.parametrize(("status", "refs"), [("conflict", [1]), ("uncertain", [])])
def test_literal_claim_is_not_missing_despite_model_verdict(
    status: str, refs: list[int]
) -> None:
    story, speech, analysis, memory = _inputs(1)
    text = "Анна сообщила Ивану о краже."
    memory["facts"][0]["text"] = text
    memory["facts"].append(
        {**memory["facts"][0], "id": "other", "text": "Иван вызвал полицию."}
    )
    narrative = {"recap": [{"sceneIds": [1], "text": text}]}
    server = Mock()
    server.chat.side_effect = [
        _reply(
            {
                "rows": [
                    {"n": 1, "scene": 1, "kind": "fact", "claim": text, "roles": _ROLES}
                ]
            }
        ),
        _reply({"rows": [{"n": 1, "status": status, "refs": refs}]}),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        checked, missing = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert checked["status"] == "confirmed" and checked["correction"] == ""
    assert checked["factIds"] == ["f1"]
    assert missing["status"] == "missing" and missing["factIds"] == ["other"]


# @verifies REQ-FACT-007
@pytest.mark.parametrize(
    ("refs", "omitted"), [([2], 1), ([1, 2], 1), ([], 1), ([1], 1)]
)
def test_identical_actions_in_different_scenes_are_not_one_occurrence(
    refs: list[int], omitted: int
) -> None:
    story, speech, analysis, memory = _inputs()
    text = "Анна открыла дверь."
    for fact in memory["facts"]:
        fact["text"] = text
    narrative = {"recap": [{"sceneIds": [1, 2], "text": text}]}
    server = Mock()
    server.chat.side_effect = [
        _reply(
            {
                "rows": [
                    {"n": 1, "scene": 2, "kind": "fact", "claim": text, "roles": _ROLES}
                ]
            }
        ),
        _reply(
            {
                "rows": [
                    {
                        "n": 1,
                        "status": "confirmed" if refs else "uncertain",
                        "refs": refs,
                    }
                ]
            }
        ),
    ]
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        checked, missing = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )["rows"]
    assert checked["factIds"] == ["f2"]
    assert missing["status"] == "missing"
    assert missing["factIds"] == [f"f{omitted}"]
    assert missing["sceneIds"] == [omitted]
    assert missing["eventIds"] == [f"e{omitted}"]


# @verifies REQ-FACT-007
def test_basalt_local_reference_cannot_turn_belief_into_a_correction() -> None:
    story, speech, analysis, memory = _inputs(116)
    analysis["scenes"] = [
        {"blocks": [{"eventIds": [e["eventId"] for e in story["events"]]}]}
    ]
    for fact in memory["facts"]:
        fact.update(kind="uncertain", important=True)
    statement = "Говорящий сообщает, что Алла грозилась разрушить их семью и хотела всё рассказать, а он не мог этого допустить."
    memory["facts"][-1].update(id="fact240", kind="belief", text=statement)
    before = deepcopy(memory)
    narrative = {"recap": [{"sceneIds": [1], "text": "Отец грозился разрушить семью."}]}

    def chat(body: Json) -> Json:
        data = json.loads(body["messages"][1]["content"])
        if "sentences" in data:
            return _reply(
                {
                    "rows": [
                        {
                            "n": 1,
                            "scene": 1,
                            "kind": "fact",
                            "claim": data["sentences"][0]["text"],
                            "roles": _ROLES,
                        }
                    ]
                }
            )
        assert data["facts"][115]["text"] == statement
        fields = body["response_format"]["json_schema"]["schema"]["properties"]["rows"][
            "items"
        ]["properties"]
        assert fields.keys() == {"n", "status", "refs"}
        return _reply({"rows": [{"n": 1, "status": "conflict", "refs": [116]}]})

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        review = generate_review(
            story, speech, analysis, narrative, memory, _TARGET, Event(), Mock()
        )
    assert memory == before
    checked, *possible, missing = review["rows"]
    assert [r["factIds"] for r in possible] == [[f"f{i}"] for i in range(1, 116)]
    assert all(r["status"] == "missing" and not r["correction"] for r in possible)
    assert checked["status"] == "uncertain"
    assert missing["status"] == "missing"
    for row in (checked, missing):
        assert row["factIds"] == ["fact240"]
        assert row["segmentIds"] == ["s116"]
        assert row["correction"] == ""
        assert "116" not in row["reason"]
        assert f"Убеждение: «{statement}»" in row["reason"]


# @verifies REQ-FACT-008
def test_draft_runs_all_stages_with_timed_memory_on_copies() -> None:
    story, speech, _, memory = _inputs()
    late = memory["facts"][1]
    late.update(
        startMs=100,
        segmentIds=["s1", "s2"],
        eventIds=["e1", "e2"],
        kind="knowledge",
        knownBy=["Иван"],
    )
    inputs = story, speech, memory
    before = deepcopy(inputs)
    seen = []

    def chat(body: Json) -> Json:
        name = body["response_format"]["json_schema"]["name"]
        seen.append(name)
        data = json.loads(body["messages"][1]["content"])
        if name == "blocks":
            if len(seen) == 1:
                assert data["items"][0]["facts"] == [memory["facts"][0]]
                assert "Свидетельство 2" not in body["messages"][1]["content"]
            else:
                assert data["items"][-1]["facts"] == [late]
            return _reply({"ends": [len(data["items"])]})
        if name == "scenes":
            return _reply({"join": False, "ends": [2]})
        if name == "sceneText":
            return _reply({"title": "Дом", "summary": "Разговор", "importance": "high"})
        if name == "threads":
            assert data["sources"] == [[280, ["f1", "f2"]]]
            return _reply({"threads": [{"sceneIds": [1]}], "links": []})
        if name == "threadText":
            return _reply(
                {
                    "threads": [{"title": "Разговор", "text": "Разговор дома."}],
                    "links": [],
                }
            )
        assert data["facts"] == [memory["facts"][data["blockIds"][0] - 1]]
        return _reply({"text": data["facts"][0]["text"] + "."})

    server = Mock(chat=chat)
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        draft = generate_draft(*inputs, {}, Event(), Mock(), "version")
    assert inputs == before
    assert seen == [
        "blocks",
        "blocks",
        "scenes",
        "sceneText",
        "threads",
        "threadText",
        "plan",
        "plan",
        "recap",
        "recap",
    ]
    assert draft["facts"] == memory["facts"]
    assert draft["scenes"][0]["summary"] == "Разговор"
    assert draft["scenes"][0]["blocks"][1]["eventIds"] == ["e2"]
    assert [r["sceneIds"] for r in draft["recap"]] == [[1], [1]]


# @verifies REQ-FACT-007
# @verifies REQ-FACT-008
def test_cancellation_after_request_does_not_publish_partial_results() -> None:
    story, speech, analysis, memory = _inputs()
    stop = Event()
    server = Mock(chat=lambda body: stop.set())
    with patch("backend.generation.dialogue.connect", return_value=nullcontext(server)):
        with pytest.raises(Cancelled):
            generate_review(
                story,
                speech,
                analysis,
                {"recap": [{"text": "Текст", "sceneIds": [1]}]},
                memory,
                _TARGET,
                stop,
                Mock(),
            )
        stop.clear()
        with pytest.raises(Cancelled):
            generate_draft(story, speech, memory, {}, stop, Mock(), "version")
