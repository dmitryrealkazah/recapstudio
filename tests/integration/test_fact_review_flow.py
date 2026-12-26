import json
from contextlib import nullcontext
from copy import deepcopy
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json
from backend.generation.fact_draft import generate_draft
from backend.generation.fact_review import generate_review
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


# @verifies REQ-FACT-007
def test_review_checks_claims_and_joins_real_sources() -> None:
    story, speech, analysis, memory = _inputs()
    memory["facts"].extend(
        [
            {
                **memory["facts"][0],
                "id": "f3",
                "text": "За окном стемнело.",
                "roles": {},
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
                            "knowledge": False,
                            "claim": "Иван сообщил Анне.",
                            "roles": {**_ROLES, "speaker": "Иван", "addressee": "Анна"},
                        },
                        {
                            "n": 1,
                            "scene": 1,
                            "knowledge": False,
                            "claim": "Стемнело.",
                            "roles": _ROLES,
                        },
                        {
                            "n": 2,
                            "scene": 1,
                            "knowledge": False,
                            "claim": "Он ушёл.",
                            "roles": _ROLES,
                        },
                        {
                            "n": 3,
                            "scene": 2,
                            "knowledge": False,
                            "claim": "Он вернулся?",
                            "roles": _ROLES,
                        },
                    ]
                }
            )
        if len(data["claims"]) == 3:
            assert [f["text"] for f in data["facts"]] == [
                "Свидетельство 1",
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
                        "reason": "Сверено по словам." if r else "Нет сведений.",
                        "correction": "",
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
    assert rows[0]["correction"] == "Свидетельство 1"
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
                            "knowledge": False,
                            "claim": s["text"],
                            "roles": _ROLES,
                        }
                        for s in data["sentences"]
                    ]
                }
            )
        refs = [f["n"] for f in data["facts"] if f["text"] == "Свидетельство 578"]
        return _reply(
            {
                "rows": [
                    {
                        "n": c["n"],
                        "status": "confirmed" if refs else "uncertain",
                        "refs": refs,
                        "reason": "Проверено.",
                        "correction": "",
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
                            "knowledge": True,
                            "claim": "Анна знала о краже.",
                            "roles": _ROLES,
                        },
                        {
                            "n": 1,
                            "scene": 2,
                            "knowledge": False,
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
                        "reason": "Подозревала."
                        if first
                        else "Тема разговора опущена.",
                        "correction": "",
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
                            "knowledge": s["n"] == 1,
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
                        "reason": "Есть признание." if refs else "Подозрение.",
                        "correction": "",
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
    assert rows[0]["correction"] == ""
    if not split:
        assert server.chat.call_count == 2


# @verifies REQ-FACT-008
def test_draft_runs_all_stages_with_timed_memory_on_copies() -> None:
    story, speech, _, memory = _inputs()
    late = memory["facts"][1]
    late.update(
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
            first, last = data["items"]
            assert (
                "Свидетельство 1" in first["text"]
                and "Свидетельство 2" not in first["text"]
            )
            assert "Свидетельство 2" in last["text"] and "Иван" in last["text"]
            return _reply(
                {
                    "join": False,
                    "groups": [
                        {"end": i, "text": t}
                        for i, t in enumerate(("Разговор", "Раскрытие"), 1)
                    ],
                }
            )
        if name == "scenes":
            return _reply(
                {
                    "join": False,
                    "groups": [
                        {
                            "end": i,
                            "title": "Дом",
                            "summary": "Разговор",
                            "importance": "high",
                        }
                        for i in (1, 2)
                    ],
                }
            )
        first, last = data["scenes"]
        assert "Свидетельство 2" not in first[-1] and "Свидетельство 2" in last[-1]
        passage = {"sceneIds": [1, 2], "text": "Разговор дома."}
        if name == "threads":
            return _reply({"threads": [{**passage, "title": "Разговор"}], "links": []})
        return _reply({name: [passage]})

    server = Mock(chat=chat)
    with (
        patch("backend.generation.dialogue.connect", return_value=nullcontext(server)),
        patch("backend.generation.narrative.connect", return_value=nullcontext(server)),
    ):
        draft = generate_draft(*inputs, {}, Event(), Mock())
    assert inputs == before
    assert seen == ["blocks", "scenes", "threads", "plan", "recap"]
    assert draft.keys() == {"scenes", "threads", "links", "plan", "recap"}
    assert draft["scenes"][1]["summary"] == "Разговор"
    assert draft["scenes"][1]["blocks"][0]["eventIds"] == ["e2"]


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
            generate_draft(story, speech, memory, {}, stop, Mock())
