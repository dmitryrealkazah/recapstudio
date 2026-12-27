import json
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.dialogue import Json
from backend.generation.facts import differences, generate_facts, relevant
from backend.inference.local_api import Target
from backend.inference.server import Cancelled, ContextOverflow, ServerError


def _sources(count: int) -> tuple[Dialogue, Transcript]:
    phrases = [
        Segment(segmentId=f"s{i}", startMs=i * 100, endMs=i * 100 + 80, text="Пауза.")
        for i in range(count)
    ]
    phrases[0]["text"] = "Ира, кажется, письмо у меня."
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[{"eventId": "e1", "segmentIds": ["s0"], "text": "Версия хронологии."}],
    )
    speech = Transcript(
        bundleId="b",
        revision="r",
        title="Тест",
        transcriptId="t",
        streamIndex=0,
        segments=phrases,
    )
    return story, speech


def _fact(**fields: object) -> Json:
    return {
        "text": "Собеседник Иры предполагает, что письмо у него.",
        "segmentIds": ["s0"],
        "kind": "suspicion",
        "important": True,
        "knownBy": [],
        "roles": {
            "speaker": "",
            "addressee": "Ира",
            "subject": "письмо",
            "actor": "",
            "action": "предполагать",
            "state": "",
        },
        **fields,
    }


def _reply(*facts: Json) -> Json:
    rows = [
        {
            "evidence": {
                "speaker": (fact.get("segmentIds") or [""])[-1],
                **{
                    role: (fact.get("segmentIds") or [""])[-1]
                    if fact["roles"].get(role)
                    else ""
                    for role in ("actor", "addressee", "subject")
                },
                "time": "",
                "certainty": "confirmed",
            },
            **fact,
        }
        for fact in facts
    ]
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": json.dumps({"facts": rows})},
            }
        ]
    }


# @verifies REQ-FACT-001
# @verifies REQ-FACT-002
def test_independent_sources_and_later_named_speaker() -> None:
    story, speech = _sources(33)
    speech["segments"][31]["text"] = "Ира, меня зовут Лев."
    speech["segments"][32]["text"] = "Нашёл письмо, оно у меня."
    story["events"].append(
        {"eventId": "e2", "segmentIds": ["s31", "s32"], "text": "Итог."}
    )
    speakers = {
        "speakers": [
            {"segmentId": "s0", "voice": "v2", "status": "candidate", "name": "Лев"}
        ]
    }
    target = Target(
        baseUrl="http://127.0.0.1:8080/v1", model="test", context=65536, reasoning="off"
    )
    confirmed = _fact(
        text="Лев сообщил Ире, что нашёл письмо.",
        kind="fact",
        knownBy=["Лев", "Ира"],
        segmentIds=["s32", "s31"],
        roles={
            "speaker": "Лев",
            "addressee": "Ира",
            "actor": "Лев",
            "action": "сообщить",
            "subject": "письмо",
            "state": "",
        },
    )
    progress = Mock()
    with (
        patch("backend.inference.local_api._models", return_value=["test"]),
        patch(
            "backend.inference.local_api._exchange",
            side_effect=[
                _reply(_fact()),
                _reply(
                    {
                        **confirmed,
                        "evidence": {
                            "speaker": "s31",
                            "addressee": "s31",
                            "actor": "s31",
                            "subject": "s32",
                            "time": "",
                            "certainty": "confirmed",
                        },
                    }
                ),
            ],
        ) as exchange,
    ):
        memory = generate_facts(story, speech, target, Event(), progress, speakers)
    first, second = [call.args[3] for call in exchange.call_args_list]
    assert first["max_tokens"] == 8192 and first["reasoning_effort"] == "off"
    assert first["response_format"]["json_schema"]["strict"]
    user = first["messages"][1]["content"]
    assert "Версия хронологии" not in user and "Нашёл" not in user
    assert json.loads(user)["speech"][0]["voice"] == "v2"
    assert "Лев" not in json.dumps(json.loads(user)["speech"][0], ensure_ascii=False)
    assert (
        json.loads(second["messages"][1]["content"])["speech"]
        == speech["segments"][32:]
    )
    assert [call.args for call in progress.call_args_list] == [(32, 33), (33, 33)]
    early, late = memory["facts"]
    assert (
        early.items()
        >= {
            **_fact(),
            "id": "fact1",
            "startMs": 0,
            "endMs": 80,
            "eventIds": ["e1"],
        }.items()
    )
    assert (
        late.items()
        >= {
            **confirmed,
            "id": "fact2",
            "startMs": 3100,
            "endMs": 3280,
            "eventIds": ["e2"],
            "segmentIds": ["s31", "s32"],
        }.items()
    )
    assert relevant(memory, 3100, 3200) == [early]
    roles = late["roles"]
    assert differences(roles, {**roles, "speaker": "Ира", "addressee": "Лев"}) == [
        {"role": "speaker", "expected": "Лев", "actual": "Ира"},
        {"role": "addressee", "expected": "Ира", "actual": "Лев"},
    ]
    assert differences(early["roles"], {**early["roles"], "speaker": "Лев"}) == []


# @verifies REQ-FACT-001
def test_name_from_later_phrase_cannot_be_used_as_early_evidence() -> None:
    story, speech = _sources(2)
    speech["segments"][1]["text"] = "Меня зовут Лев."
    guess = _fact(knownBy=["лев"])
    guess["roles"].update(
        speaker="Лев", subject="лев", state="ЛЕВ уверен", action="предполагать"
    )
    leaked = _fact(
        text="Лев предполагает, что письмо у него.",
        roles=dict.fromkeys(guess["roles"], ""),
    )
    later = _fact(
        kind="knowledge",
        text="Говорящий представился.",
        segmentIds=["s1"],
        knownBy=["Лев"],
        roles={
            **_fact()["roles"],
            "speaker": "Лев",
            "action": "представиться",
            "subject": "",
            "addressee": "",
        },
    )
    with patch("backend.generation.facts.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = _reply(later, guess, leaked)
        memory = generate_facts(story, speech, None, Event(), Mock())
    chat.assert_called_once()
    assert [row["kind"] for row in memory["facts"]] == [
        "suspicion",
        "uncertain",
        "knowledge",
    ]
    early = relevant(memory, 0, 80)
    assert len(early) == 2 and "лев" not in str(early).casefold()
    assert early[0]["knownBy"] == []
    assert early[1]["text"] == speech["segments"][0]["text"]
    assert memory["facts"][-1]["knownBy"] == ["Лев"]


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    "text,subject",
    [
        ("Письмо у Льва.", "Льва"),
        ("Письмо получил Аркадий.", "Аркадий"),
        ("Аркадий получил письмо.", "брат Аркадия"),
    ],
)
def test_unlinked_capitalized_name_in_prose_or_subject(text: str, subject: str) -> None:
    story, speech = _sources(2)
    speech["segments"][1]["text"] = "Это Лев."
    indirect = _fact()
    indirect["roles"]["subject"] = subject
    with patch("backend.generation.facts.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = _reply(_fact(text=text), indirect)
        memory = generate_facts(story, speech, None, Event(), Mock())
    chat.assert_called_once()
    fallback, cleaned = memory["facts"]
    assert fallback["text"] == speech["segments"][0]["text"]
    assert fallback["kind"] == "uncertain" and not any(fallback["roles"].values())
    assert cleaned["roles"]["subject"] == ""
    assert cleaned["roles"]["addressee"] == "Ира"
    assert cleaned["kind"] == "suspicion"


# @verifies REQ-FACT-001
def test_common_sentence_starter_is_not_a_name_but_a_voice_hint_is_protected() -> None:
    story, speech = _sources(2)
    speech["segments"][1]["text"] = "Что случилось?"
    hints = {
        "speakers": [
            {"segmentId": "s1", "voice": "v1", "status": "candidate", "name": "Пётр"}
        ]
    }
    leaked = _fact(text="Возможно, письмо потерял петр.")
    with patch("backend.generation.facts.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = _reply(_fact(), leaked)
        memory = generate_facts(story, speech, None, Event(), Mock(), hints)
    chat.assert_called_once()
    normal, fallback = memory["facts"]
    assert normal["kind"] == "suspicion" and normal["text"] == _fact()["text"]
    assert normal["roles"] == _fact()["roles"]
    assert fallback["kind"] == "uncertain"
    assert fallback["text"] == speech["segments"][0]["text"]


# @verifies REQ-FACT-001
def test_unknown_people_and_unsupported_case_do_not_restart_window() -> None:
    story, speech = _sources(1)
    speech["segments"][0]["text"] = (
        "Ира, он не видел Петра. Кто-то звонил, не установлено кто."
    )
    fact = _fact(knownBy=["кто-то", "он", "не установлено", "Пётр", "Ира"])
    fact["roles"].update(speaker="Пётр", subject="Петра", action="видел")
    with patch("backend.generation.facts.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = _reply(fact)
        memory = generate_facts(story, speech, None, Event(), Mock())
    chat.assert_called_once()
    row = memory["facts"][0]
    assert row["knownBy"] == ["Ира"]
    assert row["roles"]["speaker"] == ""
    assert row["roles"]["addressee"] == "Ира"


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    "bad",
    [
        {"segmentIds": ["s1"]},
        {"segmentIds": []},
        {"segmentIds": ["s0", "s0"]},
        {"kind": "probably"},
        {"knownBy": [None]},
        {"knownBy": ["v2"]},
        {"important": 1},
        {"roles": {}},
        {"eventIds": ["fake"]},
    ],
)
def test_invalid_memory_is_not_published(bad: Json) -> None:
    with patch("backend.generation.facts.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = _reply(_fact(**bad))
        with pytest.raises(ServerError):
            generate_facts(*_sources(1), None, Event(), Mock())


# @verifies REQ-FACT-001
def test_cancel_between_windows() -> None:
    stop = Event()
    with patch("backend.generation.facts.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = _reply()
        with pytest.raises(Cancelled):
            generate_facts(*_sources(9), None, stop, lambda *_: stop.set())
        chat.assert_called_once()


# @verifies REQ-FACT-001
def test_split_window_cannot_republish_previous_sources_alone() -> None:
    with patch("backend.generation.facts.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            ContextOverflow("Мало места"),
            _reply(_fact()),
            _reply(_fact()),
            _reply(),
        ]
        memory = generate_facts(*_sources(2), None, Event(), Mock())
    assert chat.call_count == 4
    before, last = [call.args[0] for call in chat.call_args_list[-2:]]
    assert json.loads(before["messages"][1]["content"])["previous"]
    assert json.loads(last["messages"][1]["content"])["previous"] == []
    fields = last["response_format"]["json_schema"]["schema"]["properties"]
    ids = fields["facts"]["items"]["properties"]["segmentIds"]
    assert ids["items"]["enum"] == ["s1"]
    assert [row["segmentIds"] for row in memory["facts"]] == [["s0"]]


# @verifies REQ-FACT-001
@pytest.mark.parametrize("voice,other", [("v2", "v3"), ("SPEAKER_00", "SPEAKER_01")])
def test_voice_labels_in_second_64k_window_do_not_restart_extraction(
    voice: str, other: str
) -> None:
    story, speech = _sources(33)
    speech["segments"][-1]["segmentId"] = "s33"
    speech["segments"][-1]["text"] = "Ира, отец хочет дождаться внуков."
    target = Target(
        baseUrl="http://127.0.0.1:8080/v1", model="test", context=65536, reasoning="off"
    )
    hints = {
        "speakers": [
            {"segmentId": "s33", "voice": voice, "status": "unknown", "name": ""},
            {"segmentId": "s31", "voice": other, "status": "unknown", "name": ""},
        ]
    }
    fact = _fact(
        text="Отец хочет дождаться внуков.",
        segmentIds=["s33"],
        kind="plan",
        knownBy=[voice.lower(), "Ира", other],
        roles={
            "speaker": voice,
            "addressee": "",
            "actor": "отец",
            "subject": "отец",
            "action": "дождаться внуков",
            "state": f"голос {other.capitalize()}",
        },
    )
    with patch("backend.generation.facts.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(),
            _reply(fact, {**fact, "text": f"Отец ({voice.lower()}) говорит."}),
        ]
        memory = generate_facts(story, speech, target, Event(), Mock(), hints)
    assert chat.call_count == 2
    normal, fallback = memory["facts"]
    assert normal["kind"] == "plan" and normal["knownBy"] == ["Ира"]
    assert normal["roles"] == {**fact["roles"], "speaker": "", "state": ""}
    assert fallback["kind"] == "uncertain"
    assert fallback["text"] == speech["segments"][-1]["text"]
    assert not any(fallback["roles"].values()) and not fallback["knownBy"]
    saved = str(memory).casefold()
    assert voice.casefold() not in saved and other.casefold() not in saved


# @verifies REQ-FACT-001
@pytest.mark.parametrize(
    "bad,reason",
    [
        ({"knownBy": ["v2"]}, "неизвестная метка голоса"),
        ({"text": "Говорящий v2."}, "неизвестная метка голоса"),
        ({"knownBy": ["speaker_00"]}, "неизвестная метка голоса"),
        ({"text": "Говорящий SpEaKeR_00."}, "неизвестная метка голоса"),
        ({"segmentIds": ["s7"]}, "неверные ссылки segmentIds"),
    ],
)
def test_last_attempt_excludes_previous_hints_and_reports_only_range_and_reason(
    bad: Json, reason: str
) -> None:
    story, speech = _sources(9)
    hints = {
        "speakers": [
            {"segmentId": "s7", "voice": "v2", "status": "candidate", "name": "Ира"},
            {"segmentId": "s6", "voice": "SPEAKER_00", "status": "unknown", "name": ""},
        ]
    }
    current = {**_fact(segmentIds=["s8"]), **bad}
    with patch("backend.generation.facts.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [_reply(), _reply(_fact(segmentIds=["s7"])), _reply(current)]
        with pytest.raises(ServerError) as error:
            generate_facts(story, speech, None, Event(), Mock(), hints)
    assert (
        str(error.value)
        == f"Неверный ответ модели при извлечении фактов, фразы 9–9: {reason}."
    )
