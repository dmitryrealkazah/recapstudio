import json
from threading import Event
from unittest.mock import Mock, call, patch

import pytest

from backend.contracts.generation import Dialogue
from backend.generation import dialogue
from backend.generation.audit import apply
from backend.generation.audit_model import generate_audit
from backend.inference.local_api import StructuredOutputError, Target
from backend.inference.server import Cancelled, ContextOverflow, ServerError
from tests.integration.test_dialogue_flow import answer, speech

_MODEL = Target(
    baseUrl="http://localhost:9000/v1",
    model="audit-test",
    context=65536,
    reasoning="off",
)
_STORY = Dialogue(
    dialogueId="original",
    transcriptId="t1",
    events=[
        {"eventId": "linked", "segmentIds": ["s1"], "text": "Иван уже уехал."},
        {
            "eventId": "visual",
            "segmentIds": [],
            "text": "Анна на вокзале.",
            "frames": [{"frameId": "frame", "timeMs": 6050}],
        },
    ],
    lines=[{"eventIds": ["linked"], "text": "Скрытый черновик."}],
)


def _row(n: int, status: str, *refs: int, text: str = "") -> dict[str, object]:
    return {"n": n, "status": status, "refs": list(refs), "text": text}


def _facts(*texts: str) -> dict[str, object]:
    return answer(rows=[{"end": i, "fact": t} for i, t in enumerate(texts, 1)])


# @verifies REQ-AUDIT-002
@pytest.mark.parametrize(
    ("linked", "proposal", "expected"),
    [
        (["s1", "s2"], " Иван уже уехал. ", "uncertain"),
        (["s1"], "Иван уже уехал.", "conflict"),
        (["s1", "s2"], "Иван уже уехал!", "conflict"),
    ],
)
def test_conflict_requires_changed_text_or_new_sources(
    linked: list[str], proposal: str, expected: str
) -> None:
    story = _STORY.copy()
    story["events"] = [
        {"eventId": "trip", "segmentIds": linked, "text": "\nИван уже уехал."}
    ]
    fact = "Иван покинул город."
    with patch.object(dialogue, "connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            answer(rows=[{"end": 2, "fact": fact}]),
            answer(rows=[_row(1, "conflict", 1, text=proposal)]),
        ]
        rows = generate_audit(story, speech("Иван уже", "уехал."), {}, Event(), Mock())
    assert rows == [
        {
            "segmentIds": ["s1", "s2"],
            "eventIds": ["trip"],
            "fact": fact,
            "status": expected,
            "text": "" if expected == "uncertain" else proposal.strip(),
        }
    ]


# @verifies REQ-AUDIT-002
def test_prompts_separate_intentions_and_require_full_evidence() -> None:
    source = speech("Пилот решил", "вернуться.", "Он ответил, что топлива мало.")
    story = Dialogue(
        dialogueId="flight",
        transcriptId="t1",
        events=[
            {
                "eventId": "decision",
                "segmentIds": ["s1", "s2"],
                "text": "Пилот решил вернуться.",
            },
            {
                "eventId": "radio",
                "segmentIds": ["s3"],
                "text": "Пилот говорил с диспетчером.",
            },
        ],
        lines=[],
    )
    detail = "Пилот сообщил о нехватке топлива."
    with patch.object(dialogue, "connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            answer(
                rows=[
                    {"end": 2, "fact": "Пилот решил вернуться."},
                    {"end": 3, "fact": detail},
                ]
            ),
            answer(rows=[_row(1, "covered", 1), _row(2, "missing", text=detail)]),
        ]
        rows = generate_audit(story, source, {"audit": _MODEL}, Event(), Mock())

    extract, compare = [c.args[0]["messages"] for c in chat.call_args_list]
    rules = extract[0]["content"]
    assert "действие, решение, намерение и исход — отдельный факт" in rules
    assert "минимальную группу фраз" in rules
    assert "Объединяй короткие фрагменты одного предложения" in rules
    checks = compare[0]["content"]
    assert "covered или merged" in checks and "подтверждает весь факт" in checks
    assert "Описание разговора не подтверждает содержание ответа" in checks
    assert "ставь missing" in checks and "только недостающую часть" in checks
    data = json.loads(compare[1]["content"])
    assert [f["speech"] for f in data["facts"]] == [[1, 2], [3]]
    assert data["events"][1] == [2, "Пилот говорил с диспетчером.", [3]]
    assert [(r["status"], r["text"]) for r in rows] == [
        ("covered", ""),
        ("missing", detail),
    ]


# @verifies REQ-AUDIT-002
# @verifies REQ-LLM-002
def test_independent_passes_multiple_facts_split_and_repeat() -> None:
    source = speech(
        "Иван только собирался.",
        "Анна на вокзале!",
        "Спустя годы он вернулся.",
        "Он вернулся.",
    )
    progress = Mock()
    with patch.object(dialogue, "connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _facts("Пропущен конец."),
            answer(
                rows=[
                    {"end": 2, "fact": "План отъезда."},
                    {"end": 2, "fact": "Место встречи."},
                ]
            ),
            _facts("Возвращение.", "Возвращение."),
            StructuredOutputError(),
            answer(
                rows=[
                    _row(1, "conflict", 1, text="Иван планировал отъезд."),
                    _row(2, "covered", 2),
                ]
            ),
            answer(
                rows=[
                    _row(1, "missing", text="Иван вернулся."),
                    _row(2, "missing", text="Иван приехал обратно."),
                ]
            ),
        ]
        result = generate_audit(_STORY, source, {"audit": _MODEL}, Event(), progress)
    connect.assert_called_once()
    assert connect.call_args.args[0] == _MODEL
    assert connect.call_args.kwargs["reply_tokens"] == 8192
    connect.return_value.__exit__.assert_called_once()
    requests = [c.args[0] for c in chat.call_args_list]
    assert all("Скрытый черновик" not in str(r) for r in requests)
    data = [json.loads(r["messages"][1]["content"]) for r in requests]
    for r, d in zip(requests[:3], data[:3], strict=True):
        assert d.keys() == {"speech", "last"}
        assert all(e["text"] not in str(r) for e in _STORY["events"])
    assert [t for d in data[1:3] for _, t in d["speech"]] == [
        s["text"] for s in source["segments"]
    ]
    assert data[4]["events"] == [
        [1, "Иван уже уехал.", [1]],
        [2, "Анна на вокзале.", []],
    ]
    assert data[4]["speech"] == data[1]["speech"]
    assert [f["speech"] for f in data[4]["facts"]] == [[1, 2], [1, 2]]
    assert data[5]["speech"] == data[2]["speech"]
    assert [r["status"] for r in result] == ["conflict", "covered", "missing", "repeat"]
    assert [r["segmentIds"] for r in result] == [
        ["s1", "s2"],
        ["s1", "s2"],
        ["s3"],
        ["s4"],
    ]
    assert [r["eventIds"] for r in result] == [["linked"], ["visual"], [], []]
    assert result[2]["text"] == "Иван вернулся." and not result[3]["text"]
    assert progress.call_args_list == [call(2, 8), call(4, 8), call(6, 8), call(8, 8)]


# @verifies REQ-AUDIT-002
@pytest.mark.parametrize(
    "bad",
    [
        _row(1, "covered", 3),
        _row(1, "conflict", 0, text="Нет"),
        _row(1, "covered", True),
        _row(1, "missing", 1, text="Ошибка"),
        _row(1, "merged", 2, 1),
        _row(2, "minor"),
        _row(1, "repeat", text="Дубль"),
        _row(1, "unknown"),
    ],
)
def test_invalid_comparison_never_returns_partial_report(bad: object) -> None:
    progress = Mock()
    with (
        patch.object(dialogue, "connect") as connect,
        pytest.raises(ServerError, match="неверный ответ"),
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _facts("А", "Б"),
            answer(rows=[_row(1, "uncertain")]),
            answer(rows=[_row(1, "minor")]),
            answer(rows=[bad]),
            answer(rows=[bad]),
        ]
        generate_audit(_STORY, speech("А", "Б"), {}, Event(), progress)
    assert chat.call_count == 5
    assert progress.call_args_list == [call(2, 4), call(3, 4)]
    connect.return_value.__exit__.assert_called_once()


# @verifies REQ-AUDIT-002
@pytest.mark.parametrize(
    "bad",
    [
        answer(rows=[{"end": True, "fact": "А"}]),
        answer(rows=[{"end": 1, "fact": "А"}] * 2),
        answer(rows=[{"end": 2, "fact": "А"}]),
        {"choices": [{"finish_reason": "length"}]},
    ],
)
def test_bad_extraction_is_bounded(bad: object) -> None:
    with patch.object(dialogue, "connect") as connect, pytest.raises(ServerError):
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = bad
        generate_audit(_STORY, speech("А"), {}, Event(), Mock())
    assert chat.call_count == 2


# @verifies REQ-AUDIT-002
def test_cancel_between_passes_and_refusal() -> None:
    with patch.object(dialogue, "connect") as connect:
        stop = Event()
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _facts("А"),
            _facts("А"),
            {"choices": [{"finish_reason": "stop", "message": {"refusal": "no"}}]},
        ]
        with pytest.raises(Cancelled):
            generate_audit(_STORY, speech("А"), {}, stop, lambda *_: stop.set())
        assert chat.call_count == 1
        with pytest.raises(ServerError, match="отказалась"):
            generate_audit(_STORY, speech("А"), {}, Event(), Mock())
        assert chat.call_count == 3


# @verifies REQ-LLM-002
# @verifies REQ-AUDIT-002
def test_context_budget_and_builtin_default() -> None:
    source = speech("Я" * 7000)
    with patch.object(dialogue, "connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        with pytest.raises(ContextOverflow):
            generate_audit(_STORY, source, {}, Event(), Mock())
        assert connect.call_args.args[0] is None
        chat.assert_not_called()
        chat.side_effect = [_facts("А"), answer(rows=[_row(1, "merged", 1, 2)])]
        result = generate_audit(_STORY, source, {"audit": _MODEL}, Event(), Mock())
        assert result[0]["eventIds"] == ["linked", "visual"]
        assert chat.call_count == 2


# @verifies REQ-AUDIT-002
def test_local_event_numbers_after_split_and_retry() -> None:
    story = _STORY.copy()
    story["events"] = [
        {
            "eventId": f"frame-{t}",
            "segmentIds": [],
            "text": str(t),
            "frames": [{"frameId": str(t), "timeMs": t}],
        }
        for t in (1000, 3100, 4500, 6100, 8000, 9000, 15000)
    ]
    with patch.object(dialogue, "connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _facts("А", "Б"),
            ContextOverflow(),
            answer(rows=[_row(1, "covered", 2)]),
            # Событие №7 есть в полной истории, но не во втором окне.
            answer(rows=[_row(1, "covered", 7)]),
            answer(rows=[_row(1, "covered", 2)]),
        ]
        source = speech("А", "Б")
        source["segments"][1].update({"startMs": 14000, "endMs": 14800})
        result = generate_audit(story, source, {}, Event(), Mock())
    assert [r["eventIds"] for r in result] == [["frame-3100"], ["frame-6100"]]
    last = chat.call_args.args[0]["messages"]
    assert "Повтори" in last[0]["content"]
    assert [e[1] for e in json.loads(last[1]["content"])["events"]] == [
        "4500",
        "6100",
        "8000",
        "9000",
        "15000",
    ]


# @verifies REQ-AUDIT-002
def test_distant_groups_cannot_borrow_each_others_events() -> None:
    source = speech("Иван уехал.", "Позже он умер.", "Конец.")
    source["segments"][1].update({"startMs": 90000, "endMs": 90800})
    source["segments"][2].update({"startMs": 180000, "endMs": 180800})
    story = _STORY.copy()
    story["events"] = [
        _STORY["events"][0],
        {
            "eventId": "screen",
            "text": "На ноутбуке некролог Ивана.",
            "segmentIds": [],
            "frames": [{"frameId": "laptop", "timeMs": 98000}],
        },
    ]
    with patch.object(dialogue, "connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _facts("Отъезд.", "Смерть.", "Конец."),
            answer(
                rows=[_row(1, "covered", 2), _row(2, "covered", 2), _row(3, "minor")]
            ),
            answer(rows=[_row(1, "covered", 1)]),
            answer(rows=[_row(1, "covered", 1), _row(2, "minor")]),
        ]
        rows = generate_audit(story, source, {}, Event(), Mock())
    batch = json.loads(chat.call_args_list[1].args[0]["messages"][1]["content"])
    assert [f["allowed"] for f in batch["facts"]] == [[1], [2], []]
    assert [r["eventIds"] for r in rows] == [["linked"], ["screen"], []]
    assert chat.call_count == 4


# @verifies REQ-AUDIT-002
def test_same_proposal_different_facts_and_later_occurrence() -> None:
    source = speech("Вошёл Иван.", "Вошла Анна.", "Вошёл Иван.")
    source["segments"][2].update({"startMs": 90000, "endMs": 90800})
    text = "В комнату вошли."
    with patch.object(dialogue, "connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            _facts("Приход Ивана.", "Приход Анны.", "Приход Ивана."),
            answer(rows=[_row(n, "missing", text=text) for n in (1, 2, 3)]),
        ]
        rows = generate_audit(_STORY, source, {}, Event(), Mock())
    assert [r["status"] for r in rows] == ["missing"] * 3
    decisions = [
        {"index": 0, "action": "reject"},
        {"index": 1, "action": "accept"},
        {"index": 2, "action": "accept"},
    ]
    corrected = apply(_STORY, source, rows, decisions, "edited")
    assert [e["segmentIds"] for e in corrected["events"] if e["text"] == text] == [
        ["s2"],
        ["s3"],
    ]
