import json
from base64 import b64encode
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.dialogue import Json
from backend.generation.recheck import generate_recheck
from backend.inference.local_api import Target
from backend.inference.server import Cancelled, ServerError
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg


def _reply(**fields: object) -> Json:
    return {
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(fields)}}
        ]
    }


def _materials() -> tuple[Dialogue, Transcript, Json]:
    phrases = {
        1: "У нас с Леной будет ребёнок.",
        45: "Катя, она беременна.",
        55: "Лена? Ясно.",
        60: "Позднее признание.",
    }
    speech = Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Речь",
        streamIndex=0,
        segments=[
            Segment(
                segmentId=f"s{i}",
                startMs=i * 100,
                endMs=i * 100 + 80,
                text=phrases.get(i, "Да."),
            )
            for i in range(1, 61)
        ],
    )
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {"eventId": f"e{i}", "text": "Старая версия", "segmentIds": [f"s{i}"]}
            for i in (1, 4, 45, 55, 60)
        ],
    )
    analysis = {
        "scenes": [
            {
                "title": "Катя беременна.",
                "summary": "Описание",
                "blocks": [{"eventIds": [e["eventId"]]}],
            }
            for e in story["events"]
        ]
    }
    return story, speech, analysis


def _ordinary() -> list[Json]:
    return [
        _reply(kind="condition", role="subject", lemma="беременность"),
        _reply(
            anchor="s45",
            priorEvidence=["s1"],
            fact="Лена беременна.",
            answer="Речь о Лене.",
            speaker="",
            addressee="Катя",
            subject="Лена",
            actor="",
            action="беременность",
            state="да",
            knowledge="",
            status="confirmed",
            alternatives=[],
            segmentIds=["s45"],
            frameIds=[],
        ),
        _reply(claimKey="title:3", status="confirmed", distinct=[]),
        _reply(
            anchor="Катя беременна",
            speaker="",
            addressee="",
            subject="Катя",
            actor="",
            action="беременность",
            state="да",
            status="confirmed",
        ),
    ]


# @verifies REQ-REV-003
@pytest.mark.parametrize("raw", ["confirmed", "uncertain.", "conflict: ..."])
def test_status_only_shows_source_without_correction(tmp_path: Path, raw: str) -> None:
    framing, observation, _, _ = _ordinary()
    fields = json.loads(observation["choices"][0]["message"]["content"])
    fields.update(answer=raw, fact="Не публиковать.")
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [framing, _reply(**fields)]
        result = _run(tmp_path, Event(), independent=True)
    assert result["status"] == "uncertain" and not result["correction"]
    assert result["segmentIds"] == ["s45"] and not result["subject"]
    assert "s45: «Катя, она беременна.»" in result["answer"]
    assert "только статус" in result["answer"] and raw not in result["answer"]
    assert (
        "Не публиковать" not in str(result) and "не проводилась" in result["challenge"]
    )


# @verifies REQ-REV-003
# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "bad",
    [
        {"answer": "Оля в сцене звонка (s347–s348, SPEAKER_02) говорит о себе."},
        {"alternatives": ["Возможно, говорит speaker_03."]},
        {"knowledge": "Об этом знал V2."},
        {"speaker": "v2"},
        {"fact": "Речь о Speaker_12."},
    ],
)
def test_voice_hint_cannot_explain_uncertain_answer(tmp_path: Path, bad: Json) -> None:
    framing, observation, _, _ = _ordinary()
    fields = json.loads(observation["choices"][0]["message"]["content"])
    fields.update(status="uncertain", anchor="", segmentIds=[], priorEvidence=[], **bad)
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [framing, _reply(**fields), _reply(**fields)]
        result = _run(tmp_path, Event())
    assert chat.call_count == 3
    assert result["status"] == "uncertain" and not result["correction"]
    assert result["segmentIds"] == ["s45"]
    assert "s45: «Катя, она беременна.»" in result["answer"]
    assert "Метка голосовой группы" in result["answer"]
    assert not result["alternatives"] and not result["speaker"]
    assert not result["subject"] and not result["knowledge"]
    assert "Оля" not in str(result) and "speaker_" not in str(result).lower()


# @verifies REQ-REV-003
def test_voice_retry_accepts_names_and_source_ids(tmp_path: Path) -> None:
    framing, observation, selection, claim = _ordinary()
    fields = json.loads(observation["choices"][0]["message"]["content"])
    fields.update(answer="Речь о Лене (s347, e204).")
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            framing,
            _reply(**(fields | {"subject": "Лена (v2)"})),
            _reply(**fields),
            selection,
            claim,
        ]
        result = _run(tmp_path, Event())
    assert chat.call_count == 5
    assert fields["answer"] in result["answer"]
    assert (
        result["subject"] == "Лена"
        and result["correction"] == "Предмет сообщения: Лена"
    )


# @verifies REQ-FACT-003
def test_neighbor_voice_does_not_identify_unmarked_targets(tmp_path: Path) -> None:
    story, speech, analysis = _materials()
    story["events"][2]["segmentIds"] = ["s46", "s47"]
    speech["segments"][45]["text"] = "Я беременна."
    speech["segments"][46]["text"] = "А что такое v2?"
    framing, observation, _, _ = _ordinary()
    fields = json.loads(observation["choices"][0]["message"]["content"])
    fields.update(
        anchor="s46",
        segmentIds=["s46", "s47"],
        answer="Оля (s46–s47, SPEAKER_02) говорит, что беременна.",
        status="uncertain",
    )
    with (
        patch(f"{__name__}._materials", return_value=(story, speech, analysis)),
        patch("backend.generation.recheck.connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [framing, _reply(**fields), _reply(**fields)]
        result = _run(tmp_path, Event())
        data = json.loads(chat.call_args.args[0]["messages"][1]["content"])
    assert set(data["speakers"]) == {"s45"}
    assert result["segmentIds"] == ["s46", "s47"]
    assert "s46: «Я беременна.»\ns47: «А что такое v2?»" in result["answer"]
    assert "Оля" not in str(result) and "SPEAKER_02" not in str(result)


# @verifies REQ-REV-003
def test_invalid_id_then_status_only_remains_error(tmp_path: Path) -> None:
    framing, observation, _, _ = _ordinary()
    fields = json.loads(observation["choices"][0]["message"]["content"])
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            framing,
            _reply(**(fields | {"segmentIds": ["s999"]})),
            _reply(**(fields | {"answer": "confirmed"})),
        ]
        with pytest.raises(ServerError, match="Повторно.*только статус"):
            _run(tmp_path, Event())
        assert chat.call_count == 3


def _run(
    tmp_path: Path,
    stop: Event,
    *,
    independent: bool = False,
    progress: Mock | None = None,
) -> Json:
    story, speech, analysis = _materials()
    return generate_recheck(
        create_project(tmp_path, Draft("Серия", 5)),
        story,
        speech,
        "e45",
        "Кто беременна? Верен ли заголовок сцены?",
        False,
        Target(
            baseUrl="http://127.0.0.1:8080/v1",
            model="test",
            context=65536,
            reasoning="low",
        ),
        analysis,
        None,
        None,
        stop,
        progress or Mock(),
        memory={
            "facts": [
                {"segmentIds": ["s1"], "endMs": 180, "text": "Старая версия"},
                {"segmentIds": ["s2", "s60"], "endMs": 6080, "text": "Будущее"},
            ]
        },
        speakers={
            "speakers": [
                {"segmentId": "s45", "voice": "v2", "name": "", "status": "narrator"}
            ]
        },
        independent=independent,
    )


# @verifies REQ-FACT-002
# @verifies REQ-FACT-003
def test_false_confirmation_of_title_and_distant_evidence(tmp_path: Path) -> None:
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = _ordinary()
        result = _run(tmp_path, Event())
        frame, primary, selection, claim = [
            json.loads(c.args[0]["messages"][1]["content"]) for c in chat.call_args_list
        ]
    assert (
        primary["memorySegmentIds"] == ["s1"]
        and primary["speakers"]["s45"]["status"] == "narrator"
    )
    assert "Старая версия" not in str(primary) and "Катя беременна" not in str(primary)
    assert "s1: У нас с Леной" in primary["speech"] and "\n…\ns4:" in primary["speech"]
    assert (
        "s45:" in primary["speech"]
        and "s55:" in primary["speech"]
        and "s60:" not in primary["speech"]
    )
    assert list(selection["claims"]) == ["title:3"]
    assert [f["text"] for f in selection["memory"]] == ["Старая версия"]
    assert frame == {"question": "Кто беременна?"}
    assert claim == {**frame, "focus": primary["focus"], "claim": "Катя беременна."}
    assert (
        result["status"] == "conflict"
        and result["correction"] == "Предмет сообщения: Лена"
    )
    assert result["differences"] == [
        {"role": "subject", "expected": "Лена", "actual": "Катя"}
    ]
    assert result["segmentIds"] == ["s1", "s45"] and result["sceneIds"] == [3]
    assert "Контекст ограничен" in result["answer"]


# @verifies REQ-FACT-002
# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("kind", "role", "lemma", "question", "phrase", "title", "observed", "claimed"),
    [
        (
            "speech",
            "speaker",
            "спросить",
            "Кто задал вопрос о ключах?",
            "Инна спросила Петра, где ключи.",
            "Пётр спросил про ключи.",
            {"speaker": "Инна", "addressee": "Пётр"},
            {"speaker": "Пётр"},
        ),
        (
            "action",
            "actor",
            "нарисовать",
            "Кто нарисовал афишу?",
            "Глеб сказал, что Нина нарисовала афишу.",
            "Глеб нарисовал афишу.",
            {"speaker": "Глеб", "actor": "Нина"},
            {"actor": "Глеб"},
        ),
        (
            "condition",
            "subject",
            "победа",
            "Кому и о чьей победе объявили?",
            "Тимур сообщил Кире о победе Риты.",
            "Кира победила и получила медаль.",
            {"speaker": "Тимур", "addressee": "Кира", "subject": "Рита"},
            {"subject": "Кира"},
        ),
        (
            "condition",
            "subject",
            "победа",
            "Кому и о чьей победе объявили?",
            "Тимур сообщил Кире о победе Риты.",
            "Тимур рассказал Кире, что Рита победила.",
            {"speaker": "Тимур", "addressee": "Кира", "subject": "Рита"},
            {"speaker": "Тимур", "addressee": "Кира", "subject": "Рита"},
        ),
    ],
)
def test_shared_focus_when_checking_a_title(
    tmp_path: Path,
    kind: str,
    role: str,
    lemma: str,
    question: str,
    phrase: str,
    title: str,
    observed: Json,
    claimed: Json,
) -> None:
    story, speech, analysis = _materials()
    speech["segments"][44]["text"] = phrase
    analysis["scenes"][2]["title"] = title
    focus = {"kind": kind, "role": role, "lemma": lemma}
    roles: Json = {
        "speaker": "",
        "addressee": "",
        "actor": "",
        "subject": "",
        "action": lemma,
        "state": "",
        "status": "confirmed",
    }
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(**focus),
            _reply(
                **(roles | observed),
                priorEvidence=[],
                anchor="s45",
                fact="Длинный пересказ с лишней деталью.",
                answer=observed[role],
                knowledge="",
                alternatives=[],
                segmentIds=["s45"],
                frameIds=[],
            ),
            _reply(
                status="conflict" if role == "actor" else "confirmed",
                claimKey="title:3",
                distinct=[role] if role == "actor" else [],
            ),
            _reply(**(roles | claimed), anchor=title),
        ]
        result = generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            question + " Верен ли заголовок сцены?",
            False,
            None,
            analysis,
            None,
            None,
            Event(),
            Mock(),
        )
        requests = [c.args[0] for c in chat.call_args_list]
    framing, source, selection, claim = [
        json.loads(r["messages"][1]["content"]) for r in requests
    ]
    assert framing == {"question": question}
    if kind == "condition":
        focus_fields = requests[0]["response_format"]["json_schema"]["schema"][
            "properties"
        ]
        assert focus_fields["role"]["enum"] == ["subject"]
    assert source["focus"] == claim["focus"] == selection["focus"] == focus
    assert title not in str(source) and "Старая версия" not in str(source)
    assert claim == {"question": question, "focus": focus, "claim": title}
    for request in (requests[1], requests[3]):
        schema = request["response_format"]["json_schema"]["schema"]["properties"]
        assert schema["action"]["enum"] == [lemma, ""]
        assert set(schema["state"]["enum"]) == {"", "да", "нет"}
    if observed == claimed:
        assert result["status"] == "confirmed"
        assert not result["differences"] and not result["correction"]
        return
    assert result["status"] == "conflict"
    assert result["differences"] == [
        {"role": role, "expected": observed[role], "actual": claimed[role]}
    ]
    assert (
        observed[role] in result["correction"] and "лишней" not in result["correction"]
    )


# @verifies REQ-FACT-002
@pytest.mark.parametrize("scenario", ["negative", "source", "claim"])
def test_unproven_swap_cannot_supply_correction(tmp_path: Path, scenario: str) -> None:
    story, speech, analysis = _materials()
    role = "subject" if scenario == "claim" else "speaker"
    phrase, title = "Инна спросила, где ключи.", "Пётр спросил, где ключи."
    focus = {"kind": "speech", "role": role, "lemma": "спросить"}
    question = "Кто задал вопрос?"
    if scenario == "negative":
        phrase = "Инна не спрашивала Петра, где ключи."
    if scenario == "claim":
        question = "О ком сообщили?"
        phrase, title = "Сообщили об Инне.", "Сообщили о Петре."
        focus = {"kind": "condition", "role": role, "lemma": "сообщить"}
    speech["segments"][44]["text"] = phrase
    analysis["scenes"][2]["title"] = title
    common = {
        "speaker": "",
        "addressee": "",
        "actor": "",
        "subject": "",
        "action": focus["lemma"],
        "state": "",
        "status": "confirmed",
    }
    left = common | {role: "Инна", "anchor": "s45"}
    right = common | {role: "Пётр", "anchor": title}
    if scenario == "claim":
        right["addressee"] = "Инна"
    else:
        left["addressee"] = "Пётр"
        if scenario == "negative":
            left["state"] = "нет"
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(**focus),
            _reply(
                **left,
                priorEvidence=[],
                fact=phrase,
                answer=phrase,
                knowledge="",
                alternatives=[],
                segmentIds=["s45"],
                frameIds=[],
            ),
            _reply(status="confirmed", claimKey="title:3", distinct=[]),
            _reply(**right),
        ]
        result = generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            question + " Верен ли заголовок сцены?",
            False,
            None,
            analysis,
            None,
            None,
            Event(),
            Mock(),
        )
        selection = json.loads(chat.call_args_list[2].args[0]["messages"][1]["content"])
    if scenario == "source":
        assert not selection["primary"]["addressee"]
        assert not result["addressee"]
    assert result["status"] == "uncertain" and not result["correction"]


# @verifies REQ-FACT-003
@pytest.mark.parametrize("pause", [False, True])
def test_reaction_does_not_follow_the_next_conversation(
    tmp_path: Path, pause: bool
) -> None:
    story, speech, _ = _materials()
    speech["segments"].extend(
        Segment(
            segmentId=f"s{i}",
            startMs=i * 100,
            endMs=i * 100 + 80,
            text="Посторонний разговор.",
        )
        for i in range(61, 130)
    )
    if pause:
        for s in speech["segments"][46:]:
            s["startMs"] += 9000
            s["endMs"] += 9000
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            *_ordinary()[:2],
            _reply(status="uncertain", claimKey="", distinct=[]),
        ]
        generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            "Кто беременна?",
            False,
            None,
            None,
            None,
            None,
            Event(),
            Mock(),
        )
        for call in chat.call_args_list[1:]:
            speech_text = json.loads(call.args[0]["messages"][1]["content"])["speech"]
            assert "s46:" in speech_text and "s105:" not in speech_text
            assert ("s47:" in speech_text) != pause


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "unsupported",
    [
        {"subject": "Лена и незнакомец"},
        {"anchor": "s1"},
        {"anchor": "s45", "segmentIds": []},
    ],
)
def test_retry_invented_participant_or_prior_phrase_as_anchor(
    tmp_path: Path, unsupported: Json
) -> None:
    framing, observation, selection, claim = _ordinary()
    values = json.loads(observation["choices"][0]["message"]["content"])
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            framing,
            _reply(**(values | unsupported)),
            observation,
            selection,
            claim,
        ]
        result = _run(tmp_path, Event())
        first, retry = [call.args[0]["messages"] for call in chat.call_args_list[1:3]]
    assert first[1] == retry[1] and "Ответ неверен" in retry[0]["content"]
    assert result["subject"] == "Лена" and "незнакомец" not in str(result)


# @verifies REQ-FACT-002
# @verifies REQ-FACT-003
def test_two_target_phrases_use_one_anchor_and_prior_dialogue(tmp_path: Path) -> None:
    story, speech, analysis = _materials()
    story["events"][2]["segmentIds"] = ["s45", "s46"]
    speech["segments"][41]["text"] = "Маша собрала макет."
    speech["segments"][44]["text"] = "Павел уточнил:"
    speech["segments"][45]["text"] = "Она закончила работу вчера."
    question = "Кто собрал макет по словам рассказчика"
    focus = {"kind": "action", "role": "actor", "lemma": "собрать"}
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(**focus),
            _reply(
                priorEvidence=["s42"],
                anchor="s46",
                actor="Маша",
                speaker="Павел",
                addressee="",
                subject="",
                action="собрать",
                state="",
                knowledge="",
                fact="Макет собрала Маша.",
                answer="Маша.",
                status="confirmed",
                segmentIds=["s45", "s46"],
                frameIds=[],
                alternatives=[],
            ),
            _reply(status="confirmed", claimKey="recap:1", distinct=[]),
            _reply(
                anchor="Павел уточнил: Маша собрала макет.",
                actor="Маша",
                speaker="Павел",
                addressee="",
                subject="",
                action="собрать",
                state="",
                status="confirmed",
            ),
        ]
        result = generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            question + " и не перепутан ли исполнитель в пересказе?",
            False,
            None,
            analysis,
            {
                "recap": [
                    {"sceneIds": [3], "text": "Павел уточнил: Маша собрала макет."}
                ]
            },
            None,
            Event(),
            Mock(),
            memory={
                "facts": [
                    {"segmentIds": ["s42"], "endMs": 4280, "text": "Вторичная версия"}
                ]
            },
            speakers={
                "speakers": [
                    {
                        "segmentId": "s45",
                        "name": "Павел",
                        "voice": "v2",
                        "status": "candidate",
                    }
                ]
            },
        )
        frame, source, _, claim = [c.args[0] for c in chat.call_args_list]
    assert json.loads(frame["messages"][1]["content"]) == {"question": question}
    data = json.loads(source["messages"][1]["content"])
    assert data["question"] == question and "Вторичная версия" not in str(data)
    assert data["memorySegmentIds"] == ["s42"] and "s45" in data["speakers"]
    assert data["speech"].index("s42: Маша") < data["speech"].index("s45: Павел")
    fields = source["response_format"]["json_schema"]["schema"]["properties"]
    assert fields["anchor"]["enum"] == ["", "s45", "s46"]
    assert "s42" in fields["priorEvidence"]["items"]["enum"]
    assert json.loads(claim["messages"][1]["content"])["focus"] == focus
    assert result["segmentIds"] == ["s42", "s45", "s46"] and result["actor"] == "Маша"
    assert result["status"] == "confirmed" and result["speaker"] == "Павел"


# @verifies REQ-FACT-003
@pytest.mark.parametrize(
    "support", ["unique", "ambiguous", "later", "outside", "absent"]
)
def test_missing_speaker_link_is_not_authorship(tmp_path: Path, support: str) -> None:
    story, speech, analysis = _materials()
    speech["segments"][44]["text"] = "Ключи нашлись!"
    speech["segments"][45]["text"] = "Они на полке."
    story["events"][2]["segmentIds"] = ["s45", "s46"]
    for i in {
        "unique": [44],
        "ambiguous": [43, 44],
        "later": [47],
        "outside": [2],
        "absent": [],
    }[support]:
        speech["segments"][i - 1]["text"] = "Рядом с Дарьей лежала книга."
    guess = _reply(
        status="confirmed",
        speaker="Дарья",
        actor="",
        subject="",
        addressee="",
        action="сказать",
        state="",
        anchor="s45",
        priorEvidence=[],
        segmentIds=["s45"],
        frameIds=[],
        fact="Домысел.",
        answer="Дарья это произнесла.",
        knowledge="Догадка.",
        alternatives=[],
    )
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(kind="speech", role="speaker", lemma="сказать"),
            guess,
            guess,
        ]
        result = generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            "Кто сказал про ключи?",
            False,
            None,
            analysis,
            None,
            None,
            Event(),
            Mock(),
            independent=True,
        )
        assert chat.call_count == 3
        source = json.loads(chat.call_args_list[1].args[0]["messages"][1]["content"])
        assert source["targetAnchors"] == ["s45", "s46"]
        assert "s45: Ключи нашлись!\ns46: Они на полке." in source["speech"]
    assert (
        result["status"] == "uncertain"
        and not result["speaker"]
        and not result["correction"]
    )
    assert "Участник" in result["answer"] and "«Ключи нашлись!»" in result["answer"]
    assert "Независимая проверка не проводилась" in result["challenge"]
    assert "«Они на полке.»" in result["answer"] and "Дарья это произнесла" not in str(
        result
    )
    assert result["segmentIds"] == (
        ["s45", "s46", "s44"] if support == "unique" else ["s45", "s46"]
    )
    assert ("не доказательство роли" in result["answer"]) == (support == "unique")
    assert ("Дарьей" in result["answer"]) == (support == "unique")


# @verifies REQ-FACT-003
@pytest.mark.parametrize("attribution", [False, True])
@pytest.mark.parametrize("mentions", [0, 1, 2])
def test_lexical_note_not_input_to_role_comparison(
    tmp_path: Path, attribution: bool, mentions: int
) -> None:
    story, speech, analysis = _materials()
    for i in range(mentions):
        speech["segments"][43 - i]["text"] = "Гриша вернул книгу."
    speech["segments"][44]["text"] = "Катя, Лена беременна."
    framing, observation, _, _ = _ordinary()
    fields = json.loads(observation["choices"][0]["message"]["content"])
    fields.update(speaker="Гриша", anchor="s45", priorEvidence=[], status="uncertain")
    if attribution:
        fields["answer"] = "Гриша произнёс эти слова."
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            framing,
            _reply(**fields),
            _reply(**fields)
            if attribution
            else _reply(status="uncertain", claimKey="", distinct=[]),
        ]
        result = generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            "Кто беременна?",
            False,
            None,
            analysis,
            None,
            None,
            Event(),
            Mock(),
        )
        selection = json.loads(
            chat.call_args_list[-1].args[0]["messages"][1]["content"]
        )
    if attribution:
        assert "primary" not in selection and "Гриша произнёс" not in str(result)
        assert "Авторство реплики не подтверждено" in result["answer"]
    else:
        assert (
            selection["primary"]["segmentIds"] == ["s45"]
            and not selection["primary"]["speaker"]
        )
    assert result["status"] == "uncertain" and not result["speaker"]
    assert ("s44: «Гриша вернул книгу.»" in result["answer"]) == (mentions == 1)
    assert result["segmentIds"] == (["s45", "s44"] if mentions == 1 else ["s45"])


# @verifies REQ-FACT-002
@pytest.mark.parametrize(
    "invalid", ["syntax", "id", "structure", "anchor", "no_sources"]
)
@pytest.mark.parametrize("invalid_first", [False, True])
def test_semantic_retry_never_masks_invalid_answer(
    tmp_path: Path, invalid: str, invalid_first: bool
) -> None:
    framing, observation, _, _ = _ordinary()
    fields = json.loads(observation["choices"][0]["message"]["content"])
    fields["answer"] = "Неверная цитата «Придуманный текст»."
    semantic = _reply(**fields)
    if invalid == "syntax":
        bad = {"choices": [{"finish_reason": "stop", "message": {"content": "{"}}]}
    else:
        changes = {
            "id": {"segmentIds": ["s999"]},
            "structure": {"extra": "ошибка"},
            "anchor": {"anchor": "Не было"},
            "no_sources": {"segmentIds": [], "priorEvidence": []},
        }
        bad = _reply(**(fields | changes[invalid]))
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = (
            [framing, bad, semantic] if invalid_first else [framing, semantic, bad]
        )
        with pytest.raises(ServerError, match="Повторно"):
            _run(tmp_path, Event())


# @verifies REQ-FACT-002
# @verifies REQ-FACT-004
@pytest.mark.parametrize("independent", [False, True])
def test_repeated_bad_claim_role_cannot_publish_the_claim(
    tmp_path: Path, independent: bool
) -> None:
    framing, observation, selection, claim = _ordinary()
    fields = json.loads(claim["choices"][0]["message"]["content"])
    fields["subject"] = "Постороннее лицо"
    bad = _reply(**fields)
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [framing, observation, selection, bad, bad]
        result = _run(tmp_path, Event(), independent=independent)
        assert chat.call_count == 5
    if independent:
        assert "не проводилась" in result["challenge"]
        assert "нет обоснованного вывода" in result["challenge"]
    else:
        assert "challenge" not in result
    assert (
        result["status"] == "uncertain"
        and not result["correction"]
        and not result["level"]
    )
    assert (
        result["segmentIds"] == ["s45"] and "Катя, она беременна." in result["answer"]
    )
    assert "Постороннее лицо" not in str(result)


def test_cancel_after_question_before_sources(tmp_path: Path) -> None:
    stop = Event()

    def frame(request: Json) -> Json:
        assert set(json.loads(request["messages"][1]["content"])) == {"question"}
        stop.set()
        return _ordinary()[0]

    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = frame
        with pytest.raises(Cancelled):
            _run(tmp_path, stop)
        chat.assert_called_once()


# @verifies REQ-FACT-003
def test_context_pressure_keeps_both_targets_and_marks_gap(tmp_path: Path) -> None:
    story, speech, analysis = _materials()
    story["events"][2]["segmentIds"] = ["s45", "s47"]
    speech["segments"][45]["text"] = "Очень длинная реплика. " * 4000
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(kind="speech", role="speaker", lemma="говорить"),
            _reply(
                anchor="",
                priorEvidence=[],
                fact="",
                answer="Неясно.",
                speaker="",
                addressee="",
                subject="",
                actor="",
                action="",
                state="",
                knowledge="",
                status="uncertain",
                alternatives=[],
                segmentIds=["s45", "s47"],
                frameIds=[],
            ),
            _reply(status="uncertain", claimKey="event:e45", distinct=[]),
        ]
        result = generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            "Кто говорит?",
            False,
            None,
            analysis,
            None,
            None,
            Event(),
            Mock(),
        )
        for call in chat.call_args_list[1:]:
            data = json.loads(call.args[0]["messages"][1]["content"])
            assert "s45: Катя, она беременна.\n…\ns47: Да." in data["speech"]
            assert data["targetRange"] == {"first": "s45", "last": "s47"}
    assert (
        result["segmentIds"] == ["s45", "s47"]
        and "Контекст ограничен" in result["answer"]
    )


# @verifies REQ-FACT-004
@pytest.mark.parametrize("stage", ["alternative", "judge"])
def test_independent_voice_label_reopens_question(tmp_path: Path, stage: str) -> None:
    alternative = _reply(
        support="evidence",
        alternative="Возможна смена темы",
        basis="Пауза" if stage == "judge" else "Говорит SPEAKER_02",
        segmentIds=["s45"],
        frameIds=[],
    )
    judge = _reply(
        forPrimary="Есть имя",
        forAlternative="Голос v2",
        uncertainty="",
        status="primary",
        segmentIds=["s45"],
        frameIds=[],
    )
    replies = [alternative] if stage == "alternative" else [alternative, judge]
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [*_ordinary(), *replies, replies[-1]]
        result = _run(tmp_path, Event(), independent=True)
    assert chat.call_count == 5 + len(replies)
    assert result["status"] == "uncertain" and not result["correction"]
    assert not result["differences"] and "не завершена" in result["challenge"]
    assert "s45: «Катя, она беременна.»" in result["answer"]
    assert "SPEAKER_02" not in str(result) and "v2" not in str(result)


# @verifies REQ-FACT-004
def test_alternative_and_judge_cannot_publish_ambiguous_fix(tmp_path: Path) -> None:
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            *_ordinary(),
            _reply(
                support="evidence",
                alternative="Возможна смена темы",
                basis="Пауза",
                segmentIds=["s45"],
                frameIds=[],
            ),
            _reply(
                forPrimary="Есть имя",
                forAlternative="Смена темы возможна",
                uncertainty="Неясно местоимение",
                status="primary",
                segmentIds=["s1", "s45"],
                frameIds=[],
            ),
        ]
        result = _run(tmp_path, Event(), independent=True)
        assert connect.call_args.args[0]["reasoning"] == "low"
        alt, judge = [
            json.loads(c.args[0]["messages"][1]["content"])
            for c in chat.call_args_list[-2:]
        ]
    assert "primary" not in alt and "claims" not in alt and "s45:" in alt["speech"]
    assert (
        "s1:" in judge["speech"]
        and judge["primary"]["subject"] == "Лена"
        and judge["alternative"]["basis"] == "Пауза"
    )
    assert result["status"] == "uncertain" and not result["correction"]
    assert all(
        s in result["challenge"]
        for s in ("Пауза", "Есть имя", "Смена темы", "Неясно", "s45")
    )


# @verifies REQ-FACT-004
def test_stop_before_judgment(tmp_path: Path) -> None:
    stop = Event()
    progress = Mock(side_effect=lambda n, total: stop.set() if n == total - 1 else None)
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            *_ordinary(),
            _reply(
                support="evidence",
                alternative="Другая тема",
                basis="Пауза",
                segmentIds=["s45"],
                frameIds=[],
            ),
        ]
        with pytest.raises(Cancelled):
            _run(tmp_path, stop, independent=True, progress=progress)
        assert chat.call_count == 5


# @verifies REQ-FACT-004
def test_invalid_alternative_cannot_replace_the_result(tmp_path: Path) -> None:
    invalid = _reply(
        support="evidence",
        alternative="Другая тема",
        basis="Пауза",
        segmentIds=["s999"],
        frameIds=[],
    )
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [*_ordinary(), invalid, invalid]
        with pytest.raises(ServerError, match="Повторно"):
            _run(tmp_path, Event(), independent=True)
        assert chat.call_count == 6


# @verifies REQ-FACT-004
@pytest.mark.parametrize("grounded", [True, False])
def test_retry_alternative_without_sources(tmp_path: Path, grounded: bool) -> None:
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            *_ordinary(),
            _reply(
                support="evidence",
                alternative="Другая тема",
                basis="Пауза",
                segmentIds=[],
                frameIds=[],
            ),
            _reply(
                support="evidence" if grounded else "none",
                alternative="Другая тема",
                basis="Пауза" if grounded else "нет основания",
                segmentIds=["s45"] if grounded else [],
                frameIds=[],
            ),
            _reply(
                forPrimary="Есть имя",
                forAlternative="Смена темы не доказана",
                uncertainty="",
                status="primary",
                segmentIds=["s1", "s45"],
                frameIds=[],
            ),
        ]
        result = _run(tmp_path, Event(), independent=True)
        first, retry, judge = [c.args[0]["messages"] for c in chat.call_args_list[4:]]
        assert first[1] == retry[1] and "Ответ неверен" in retry[0]["content"]
        alternative = json.loads(judge[1]["content"])["alternative"]
        assert alternative["segmentIds"] == (["s45"] if grounded else [])
        assert ("нет основания" in result["challenge"]) == (not grounded)


# @verifies REQ-FACT-004
# @verifies REQ-FACT-005
@pytest.mark.parametrize("detail", [False, True])
def test_visual_code_v2_is_not_a_voice_label(tmp_path: Path, detail: bool) -> None:
    story, speech, analysis = _materials()
    story["events"][2]["text"] = "Код V2."
    frames = [{"frameId": "f1", "timeMs": 40, "png": "frame", "original": True}]
    reading = {
        "crops": [{"frameId": "f1", "timeMs": 40, "png": "crop", "ocr": "V2"}],
        "ocrStatus": "read",
        "ocrText": "V2",
    }
    roles = dict.fromkeys(("speaker", "addressee", "subject", "actor"), "")
    roles.update(action="надпись", state="V2", status="confirmed")
    refs = {"segmentIds": [], "frameIds": ["f1"]}
    replies = (
        [_reply(status="confirmed", reading="V2", frameIds=["f1"])]
        if detail
        else [
            _reply(kind="condition", role="state", lemma="надпись"),
            _reply(
                **roles,
                **refs,
                answer="На табличке V2.",
                fact="Код V2.",
                knowledge="",
                alternatives=[],
            ),
        ]
    )
    replies.extend(
        [
            _reply(
                status="confirmed", claimKey="event:e45", segmentIds=[], distinct=[]
            ),
            _reply(**roles, anchor="Код V2"),
        ]
    )
    if not detail:
        replies.extend(
            [
                _reply(**refs, support="evidence", alternative="Не V2?", basis="Блик"),
                _reply(
                    **refs,
                    forPrimary="Видно V2",
                    forAlternative="Блик не закрывает код",
                    uncertainty="",
                    status="primary",
                ),
            ]
        )
    with (
        patch("backend.generation.recheck.extract", return_value=(0, 80, frames)),
        patch("backend.generation.detail.inspect_detail", return_value=reading),
        patch("backend.generation.recheck.connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = replies
        result = generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            "Какой код?",
            True,
            None,
            analysis,
            None,
            None,
            Event(),
            Mock(),
            detail=detail,
            independent=not detail,
        )
    assert chat.call_count == len(replies)
    assert result["status"] == "confirmed" and not result["correction"]
    if detail:
        assert result["detail"]["ocrText"] == "V2" and "«V2»" in result["answer"]
    else:
        assert "На табличке V2." in result["answer"]
        assert "Не V2?" in result["challenge"] and "Видно V2" in result["challenge"]


# @verifies REQ-FACT-004
# @verifies REQ-FACT-005
def test_contradictory_crop_judgment_revokes_correction(tmp_path: Path) -> None:
    story, speech, analysis = _materials()
    story["events"][2]["text"] = "Код 71."
    frames = [{"frameId": "f1", "timeMs": 40, "png": "frame", "original": True}]
    detail = {
        "crops": [{"frameId": "f1", "timeMs": 40, "png": "crop", "ocr": "17"}],
        "ocrStatus": "read",
        "ocrText": "17",
    }
    with (
        patch("backend.generation.recheck.extract", return_value=(0, 80, frames)),
        patch("backend.generation.detail.inspect_detail", return_value=detail),
        patch("backend.generation.recheck.connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(status="confirmed", reading="17", frameIds=["f1"]),
            _reply(
                status="conflict",
                claimKey="event:e45",
                segmentIds=[],
                distinct=["state"],
            ),
            _reply(
                status="confirmed",
                anchor="Код 71",
                speaker="",
                addressee="",
                subject="",
                actor="",
                action="надпись",
                state="71",
            ),
            _reply(
                support="evidence",
                alternative="чтения различаются",
                basis="разные фрагменты",
                segmentIds=[],
                frameIds=["f1"],
            ),
            _reply(
                forPrimary="нет подтверждения",
                forAlternative="есть расхождения",
                uncertainty="",
                status="primary",
                segmentIds=[],
                frameIds=["f1"],
            ),
        ]
        result = generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            "Какой код?",
            True,
            None,
            analysis,
            None,
            None,
            Event(),
            Mock(),
            detail=True,
            independent=True,
        )
    assert result["differences"] == [
        {"role": "state", "expected": "17", "actual": "71"}
    ]
    assert result["status"] == "uncertain" and not result["correction"]
    assert "Оценка: не установлено" in result["challenge"]


# @verifies REQ-FACT-005
def test_crops_are_images_not_ocr_prompts(tmp_path: Path) -> None:
    film = tmp_path / "Кадры.mkv"
    ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=6", "-c:v", "libx264", str(film)
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story, speech, analysis = _materials()
    story["events"][2]["frames"] = [{"frameId": "f100", "timeMs": 4000}]
    region = {"x": 0.2, "y": 0.1, "width": 0.5, "height": 0.5}
    with (
        patch("backend.generation.recheck.connect") as connect,
        patch("backend.generation.detail.recognize") as ocr,
    ):
        ocr.side_effect = lambda images, stop: ["Код 17"] * len(images)
        chat = connect.return_value.__enter__.return_value.chat

        def respond(request: Json) -> Json:
            parts = request["messages"][1]["content"]
            if isinstance(parts, list):
                frame = json.loads(parts[0]["text"])["frames"][0]
                return _reply(
                    status="confirmed", reading="Код 71", frameIds=[frame["frameId"]]
                )
            return _reply(
                status="uncertain", claimKey="event:e45", segmentIds=[], distinct=[]
            )

        chat.side_effect = respond
        result = generate_recheck(
            project,
            story,
            speech,
            "e45",
            "Какой код?",
            True,
            None,
            analysis,
            None,
            None,
            Event(),
            Mock(),
            detail=True,
            region=region,
        )
        parts = chat.call_args_list[0].args[0]["messages"][1]["content"]
    assert "Код 17" not in parts[0]["text"] and "ocr" not in parts[0]["text"]
    assert [p["image_url"]["url"] for p in parts if p["type"] == "image_url"] == [
        "data:image/png;base64," + c["png"] for c in result["detail"]["crops"]
    ]
    assert (
        result["detail"]["ocrText"] == "Код 17"
        and result["detail"]["ocrStatus"] == "read"
    )
    assert (
        result["status"] == "uncertain"
        and not result["correction"]
        and "Код 71" not in str(result)
    )


# @verifies REQ-FACT-005
# @verifies REQ-REV-002
def test_frames_and_crops_share_ipc_limit(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)

    def png(side: int) -> str:
        image = rng.integers(256, size=(side, side, 3), dtype=np.uint8)
        ok, data = cv2.imencode(".png", image)
        assert ok
        return b64encode(data.tobytes()).decode("ascii")

    frame_png, crop_png = png(512), png(1024)
    frames = [
        {"frameId": f"f{i}", "timeMs": i * 40, "original": i == 0, "png": frame_png}
        for i in range(5)
    ]
    crops = [
        {
            "frameId": f"f{i}",
            "timeMs": i * 40,
            "x": 20,
            "y": 12,
            "width": 200,
            "height": 200,
            "ocr": "17",
            "png": crop_png,
        }
        for i in (3, 1)
    ]
    limit = 12 * 1024**2
    sizes = [len(frames) * len(frame_png), len(crops) * len(crop_png)]
    assert max(sizes) < limit < sum(sizes)
    detail = {"crops": crops, "ocrStatus": "read", "ocrText": "17"}
    story, speech, analysis = _materials()
    with (
        patch("backend.generation.recheck.extract", return_value=(0, 200, frames)),
        patch("backend.generation.detail.inspect_detail", return_value=detail),
        patch("backend.generation.recheck.connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _reply(status="confirmed", reading="17", frameIds=["f3"]),
            _reply(status="uncertain", claimKey="", segmentIds=[], distinct=[]),
        ]
        result = generate_recheck(
            create_project(tmp_path, Draft("Серия", 5)),
            story,
            speech,
            "e45",
            "Какой код?",
            True,
            None,
            analysis,
            None,
            None,
            Event(),
            Mock(),
            detail=True,
        )
        parts = chat.call_args_list[0].args[0]["messages"][1]["content"]
        assert parts[2]["image_url"]["url"] == "data:image/png;base64," + crop_png
    previews = result["frames"] + result["detail"]["crops"]
    assert sum(len(row["png"]) for row in previews) <= limit
    assert len(result["frames"]) == len(frames)
    assert {**result["detail"], "crops": crops} == detail
    for original, preview in zip(frames + crops, previews, strict=True):
        assert {**preview, "png": original["png"]} == original
