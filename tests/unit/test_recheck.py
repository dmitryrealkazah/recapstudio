import json
from base64 import b64decode, b64encode
from struct import unpack
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from backend.contracts.generation import Dialogue, Transcript
from backend.generation.dialogue import Json
from backend.generation.recheck import (
    _levels,
    _questions,
    _schema,
    _source_number,
    generate_recheck,
)
from backend.generation.recheck_frames import _positions, previews
from backend.inference.server import Cancelled, ServerError
from backend.project import ProjectFile


def _check(
    fields: Json,
    stop: Event,
    *,
    compare: bool = False,
    retry: bool = False,
    cancel: str = "",
    calls: list[Json] | None = None,
    uncertain: bool = False,
    question: str = "Кто беременна?",
) -> Json:
    speech = Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=0,
        segments=[
            {
                "segmentId": "s1",
                "startMs": 100,
                "endMs": 200,
                "text": "Катя, Лена беременна.",
            }
        ],
    )
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[{"eventId": "e1", "segmentIds": ["s1"], "text": "Катя беременна."}],
    )
    answer: Json = {
        "priorEvidence": [],
        "anchor": "s1",
        "status": "uncertain" if uncertain else "confirmed",
        "answer": "Беременна Лена, не Катя.",
        "fact": "" if uncertain else "Кате сообщили о беременности Лены.",
        "speaker": "",
        "addressee": "Катя",
        "subject": "Лена",
        "action": "беременность",
        "state": "да",
        "actor": "",
        "knowledge": "",
        "alternatives": [],
        "segmentIds": ["s1"],
        "frameIds": [],
    }
    review: Json = {
        "status": "conflict",
        "claimKey": "event:e1",
        "distinct": [],
    }
    attempts = 0

    def reply(request: Json) -> Json:
        nonlocal attempts
        data = json.loads(request["messages"][1]["content"])
        if data.keys() == {"question"}:
            frame = {"kind": "condition", "role": "subject", "lemma": "беременность"}
            return {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps(frame)}}
                ]
            }
        if calls is not None:
            calls.append(request)
        if cancel == "chat":
            stop.set()
        second = "primary" in data
        result = review if second else answer
        if "claim" in data:
            result = {
                "anchor": "Катя беременна",
                "subject": "Катя",
                "actor": "",
                "addressee": "",
                "speaker": "",
                "action": "беременность",
                "state": "да",
                "status": "confirmed",
            }
        if second == compare:
            attempts += 1
            if not retry or attempts == 1:
                result = {**result, **fields}
        return {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
            ]
        }

    with patch("backend.generation.recheck.connect") as connect:
        connect.return_value.__enter__.return_value.chat.side_effect = reply
        return generate_recheck(
            Mock(spec=ProjectFile),
            story,
            speech,
            "e1",
            question,
            False,
            None,
            None,
            None,
            None,
            stop,
            lambda current, total: stop.set() if cancel == "between" else None,
        )


# @verifies REQ-REV-003
def test_addressee_is_not_subject() -> None:
    calls: list[Json] = []
    result = _check({}, Event(), calls=calls)
    first, second, parsed = calls
    assert json.loads(parsed["messages"][1]["content"]) == {
        "question": "Кто беременна?",
        "focus": {"kind": "condition", "role": "subject", "lemma": "беременность"},
        "claim": "Катя беременна.",
    }
    sources = json.loads(first["messages"][1]["content"])
    assert sources["speech"] == "s1: Катя, Лена беременна." and "events" not in sources
    assert sources["targetRange"] == {"first": "s1", "last": "s1"}
    assert "targetQuotes" not in sources
    assert (
        json.loads(second["messages"][1]["content"])["claims"]["event:e1"]["text"]
        == "Катя беременна."
    )
    schema = first["response_format"]["json_schema"]["schema"]["properties"]
    assert list(schema)[:2] == ["priorEvidence", "anchor"]
    assert schema["anchor"]["enum"] == ["", "s1"]
    assert list(schema).index("subject") < list(schema).index("fact")
    assert schema["priorEvidence"]["maxItems"] == 0
    assert schema["frameIds"]["maxItems"] == 0
    assert schema["segmentIds"]["items"]["enum"] == ["s1"]
    versions = second["response_format"]["json_schema"]["schema"]["properties"]
    assert versions.keys() == {"claimKey", "status", "distinct"}
    assert versions["claimKey"]["enum"] == ["", "event:e1"]
    assert (result["addressee"], result["subject"], result["speaker"]) == (
        "Катя",
        "Лена",
        "",
    )
    assert result["level"] == "Событие e1: «Катя беременна.»" and result[
        "segmentIds"
    ] == ["s1"]
    assert result["correction"] == "Предмет сообщения: Лена"
    assert not result.keys() & {"fact", "claimKey", "priorEvidence"}


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Верно ли названа сцена?", "title"),
        ("Сцена правильно названа?", "title"),
        ("Нет ли ошибки в названии этой сцены?", "title"),
        ("Что с заголовком сцены?", "title"),
        ("В описании сцены нет противоречия?", "summary"),
        ("Верно ли описана эта сцена?", "summary"),
        ("Сверь с итоговым пересказом", "recap"),
        ("В сюЖЕТной линии всё верно?", "thread"),
        ("Правильно ли в этом событии указаны роли?", "event"),
        ("В истории героини есть ошибка?", "history"),
        ("Верны ли заголовок и описание сцены?", {"title", "summary"}),
        ("Верны ли описание и заголовок сцены?", {"title", "summary"}),
        ("Кто в сцене назван свидетелем?", None),
        ("Что не так в событии или пересказе?", {"event", "recap"}),
        ("Какой заголовок документа читается?", None),
        ("Что произошло в сцене?", None),
        ("Кто кого спрашивает?", None),
    ],
)
def test_comparison_level(question: str, expected: str | set[str] | None) -> None:
    assert _levels(question) == (
        {expected} if isinstance(expected, str) else expected or set()
    )


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    "question",
    ["Кому адресован вопрос „О ком идёт речь?“", "Кому рассказали о чьём-то визите?"],
)
def test_quoted_question_does_not_force_subject(question: str) -> None:
    roles = _schema({"question": question})["properties"]["role"]["enum"]
    assert "addressee" in roles
    for compound in ("Кому и о ком говорят?", "Кому и о чьём отъезде сообщили?"):
        assert _schema({"question": compound})["properties"]["role"]["enum"] == [
            "subject"
        ]


def test_comparison_tail_requires_a_version_but_not_necessarily_one_level() -> None:
    observation = "Кому и о чьей награде сообщает ведущий"
    tail = "не перепутаны ли роли в событии и пересказе?"
    assert _questions(f"{observation} и {tail}") == (observation, tail)
    single = "Кто выдал диплом и не перепутал ли ведущий фамилии?"
    assert _questions(single) == (single, single)


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Кто беременна и верно ли это указано в итоговом пересказе?", "Кто беременна"),
        (
            "Кто сменил маршрут, и не перепутан ли водитель в пересказе?",
            "Кто сменил маршрут",
        ),
        ("Кто выиграл? А не перепутаны ли команды в пересказе?", "Кто выиграл?"),
        (
            "Что произошло в этом событии? Верно ли это в итоговом пересказе?",
            "Что произошло в этом событии?",
        ),
    ],
)
def test_missing_requested_source_keeps_independent_fact(
    question: str, expected: str
) -> None:
    calls: list[Json] = []
    result = _check({}, Event(), calls=calls, question=question)
    assert len(calls) == 1
    assert json.loads(calls[0]["messages"][1]["content"])["question"] == expected
    assert (
        result["status"] == "uncertain"
        and result["answer"] == "Беременна Лена, не Катя."
    )
    assert result["segmentIds"] == ["s1"] and not result["eventIds"]
    assert not result["level"] and not result["correction"]
    single = "Верна ли подпись в пересказе?"
    assert _questions(single) == (single, single)


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Верно ли это в сюжетной линии №2?", "2"),
        ("Верно ли названа сцена № 12?", "12"),
        ("Сцена №2 правильно описана?", "2"),
        ("Верно ли описание сцены 3?", "3"),
        ("Что в сюжетной линии сказано про 12 дней?", None),
        ("В сюжетной линии 3 персонажа?", None),
        ("Что в сюжетных линиях №1 и №2?", None),
        ("Сравни описания сцены №1 и сцены №2", None),
        ("В итоговом пересказе №2", None),
    ],
)
def test_source_number_only_when_unambiguous(
    question: str, expected: str | None
) -> None:
    assert _source_number(question, next(iter(_levels(question)), None)) == expected


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("fields", "compare"),
    [
        ({"segmentIds": []}, False),
        ({"segmentIds": ["s2"]}, False),
        ({"priorEvidence": ["s1"]}, False),
        ({"frameIds": ["f1"]}, False),
        ({"eventIds": ["e2"]}, True),
        ({"claimKey": ""}, True),
        ({"claimKey": "title:9"}, True),
        ({"claimKey": "event:e2"}, True),
        ({"segmentIds": ["s1", "s1"]}, False),
        ({"fact": ""}, False),
        ({"fact": "primary.actor"}, False),
        ({"anchor": "Домысел"}, False),
        (
            {
                "answer": "Она говорит: «Выдуманная цитата».",
                "anchor": "нет такой фразы",
            },
            False,
        ),
        ({"answer": "Она говорит: «Выдуманная цитата».", "segmentIds": []}, False),
        ({"correction": "Катя беременна."}, True),
        ({"level": ""}, True),
        ({"answer": None}, False),
        ({"answer": ""}, False),
        ({"answer": "confirmed", "anchor": "s999"}, False),
        ({"answer": "confirmed", "segmentIds": ["s999"]}, False),
        ({"answer": "confirmed", "fact": ""}, False),
        (
            {
                "answer": "uncertain",
                "status": "uncertain",
                "anchor": "",
                "segmentIds": [],
            },
            False,
        ),
        ({"frames": []}, False),
        ({"speaker": "P034"}, False),
        ({"addressee": "s1"}, False),
        ({"actor": "Р102 (мать)"}, False),
        ({"subject": "Другой персонаж"}, True),
    ],
)
def test_reject_unfounded_or_invalid_correction(fields: Json, compare: bool) -> None:
    calls: list[Json] = []
    with pytest.raises(ServerError, match="Повторно.*ссылки"):
        _check(fields, Event(), compare=compare, calls=calls)
    assert len(calls) == (3 if compare else 2)


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("confirmed. Речь о Лене.", "Речь о Лене."),
        ("confirmed. -5 °C", "-5 °C"),
        ("confirmed -5 °C", "-5 °C"),
        ("UNCERTAIN: Речь о Лене.", "Речь о Лене."),
        ("conflict — Речь о Лене.", "Речь о Лене."),
        ("В тексте confirmed. Далее conflict.", "В тексте confirmed. Далее conflict."),
        ("confirmedness и uncertainty", "confirmedness и uncertainty"),
    ],
)
def test_only_leading_status_is_removed(raw: str, expected: str) -> None:
    result = _check(
        {"answer": raw}, Event(), question="Кто беременна? Верно ли это в пересказе?"
    )
    assert result["answer"] == expected
    assert result["status"] == "uncertain" and not result["correction"]


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    "quote", ["«Выдуманная цитата»", "“Слова модели”", '"Ложная реплика"']
)
def test_repeated_bad_quotation_uses_target_verbatim(quote: str) -> None:
    calls: list[Json] = []
    result = _check(
        {
            "answer": f"Она говорит: {quote}.",
            "knowledge": "недостоверно",
            "alternatives": ["догадка"],
        },
        Event(),
        calls=calls,
    )
    assert len(calls) == 2
    assert result["status"] == "uncertain" and result["segmentIds"] == ["s1"]
    assert (
        "Цитата" in result["answer"]
        and "s1: «Катя, Лена беременна.»" in result["answer"]
    )
    assert not any(
        result[k]
        for k in (
            "correction",
            "speaker",
            "addressee",
            "subject",
            "actor",
            "alternatives",
            "differences",
            "knowledge",
            "level",
        )
    )
    assert quote not in str(result) and quote not in str(calls[1])


# @verifies REQ-REV-003
@pytest.mark.parametrize(
    ("fields", "compare"),
    [
        ({"speaker": "P034"}, False),
        ({"segmentIds": ["s99"]}, False),
        ({"claimKey": "event:e2"}, True),
    ],
)
def test_retry_only_invalid_stage(fields: Json, compare: bool) -> None:
    calls: list[Json] = []
    result = _check(fields, Event(), compare=compare, retry=True, calls=calls)
    assert result["subject"] == "Лена" and result["status"] == "conflict"
    assert len(calls) == 4
    assert "Ответ неверен" in calls[2 if compare else 1]["messages"][0]["content"]


# @verifies REQ-REV-003
def test_versions_cannot_upgrade_uncertainty() -> None:
    calls: list[Json] = []
    with pytest.raises(ServerError, match="сверка версий"):
        _check({}, Event(), uncertain=True, calls=calls)
    assert len(calls) == 3
    schema = calls[1]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["status"]["enum"] == ["uncertain"]


# @verifies REQ-REV-003
@pytest.mark.parametrize("when", ["chat", "between"])
def test_cancel_before_and_during_chat(when: str) -> None:
    stop = Event()
    calls: list[Json] = []
    with pytest.raises(Cancelled):
        _check({}, stop, cancel=when, calls=calls)
    with pytest.raises(Cancelled):
        _check({}, stop, calls=calls)
    assert len(calls) == 1


# @verifies REQ-REV-002
def test_bounded_sampling_and_close_anchors() -> None:
    points = _positions(100, 100000, {100, 100000}, 5)
    assert len(points) == 12 and points == sorted(set(points))
    assert points[0] == 100 and points[-1] == 100000 and 50050 in points
    assert _positions(1, 3, {1, 3}, 5) == [1, 2, 3]
    assert _positions(49, 54, {50, 54}, 5) == [49, 50, 52, 54]
    assert _positions(49, 59, {50, 54, 58}, 5) == [49, 50, 52, 54, 56, 58, 59]
    assert _positions(1, 1, {1}, 5) == [1]
    original = set(range(0, 100, 2))
    assert set(_positions(0, 98, original, 5)) - original


# @verifies REQ-REV-002
def test_large_png_batch_reduced_for_ipc_without_changing_refs() -> None:
    pixels = np.random.default_rng(42).integers(
        256, size=(576, 1024, 3), dtype=np.uint8
    )
    ok, image = cv2.imencode(".png", pixels)
    assert ok
    png = b64encode(image.tobytes()).decode("ascii")
    frames: list[Json] = [
        {"frameId": f"f{i}", "timeMs": i * 40, "original": i == 0, "png": png}
        for i in range(6)
    ]
    small = previews(frames, Event())
    assert len(small) == len(frames)
    assert sum(len(f["png"]) for f in small) < 12 * 1024**2
    for full, preview in zip(frames, small, strict=True):
        assert {**preview, "png": png} == full
        assert unpack(">II", b64decode(preview["png"])[16:24]) == (512, 288)


# @verifies REQ-REV-002
def test_square_png_overhead_exceeds_base64_limit_at_512px() -> None:
    rng = np.random.default_rng(42)
    frames: list[Json] = []
    for i in range(12):
        pixels = rng.integers(256, size=(512, 512, 3), dtype=np.uint8)
        ok, image = cv2.imencode(".png", pixels)
        assert ok
        frames.append(
            {"frameId": f"f{i}", "png": b64encode(image.tobytes()).decode("ascii")}
        )
    limit = 12 * 1024**2
    assert sum(len(f["png"]) for f in frames) > limit
    small = previews(frames, Event())
    assert sum(len(f["png"]) for f in small) <= limit
    assert [f["frameId"] for f in small] == [f["frameId"] for f in frames]
    for frame in small:
        width, height = unpack(">II", b64decode(frame["png"])[16:24])
        assert 0 < width == height < 512
