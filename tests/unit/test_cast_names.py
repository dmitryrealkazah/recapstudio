from threading import Event
from unittest.mock import Mock

import pytest

from backend.cast import name_model, names
from backend.contracts.generation import Segment
from backend.inference.server import Cancelled, ServerError


# @verifies REQ-CAST-007
@pytest.mark.parametrize("kind", ["self", "address"])
def test_absent_or_invented(kind: str) -> None:
    for text in (
        "Алла её зовут",
        "А это Алла.",
        "«Алла!»",
        "Алла уехала.",
        "Алла, она уехала?",
        "Аллочка!",
    ):
        assert not name_model.literal(text, "Алла", kind)
    assert not name_model.literal("Я Алла.", "Я Алла", kind)


# @verifies REQ-CAST-007
# @verifies REQ-CAST-009
def test_exchange_of_names_and_repeated_address() -> None:
    lines = ["Я забыл представиться.", "Максим.", "А, Оля.", "Очень приятно, Оля."]
    segments = [
        Segment(
            segmentId=f"s{135 + i}", text=text, startMs=i * 1000, endMs=(i + 1) * 1000
        )
        for i, text in enumerate(lines)
    ]
    frames = {f"f{i}": (i, {p: "YWJj"}) for i, p in enumerate(["P1", "P1", "P2", "P1"])}
    speaking = {0: "P1", 1: "P1", 2: "P2", 3: "P1"}
    claims = []
    for i, name, kind, f in [
        (1, "Максим", "self", 1),
        (2, "Оля", "self", 2),
        (3, "Оля", "address", 2),
    ]:
        assert name_model.literal(lines[i], name, kind)
        row = {
            "kind": kind,
            "name": name,
            "frameId": f"f{f}",
            "speaker": speaking[i],
            "addressee": "P1" if i == 2 else "P2",
        }
        claim = names._evidence(row, segments, i, frames, speaking)
        assert claim and claim[1]
        claims.append(claim)
        for invalid in (
            {"frameId": "f9"},
            {"frameId": "f0"},
            {"speaker": row["addressee"]},
            {"addressee": "P9"},
        ):
            assert names._evidence(row | invalid, segments, i, frames, speaking) is None
    verdict = Mock(return_value=True)
    result = names._resolve({"P1", "P2"}, claims * 2, segments, verdict)
    assert not result["P1"]["name"] and not result["P2"]["name"]
    assert [r["text"] for r in result["P2"]["evidence"]] == lines[2:]
    assert result["P1"]["evidence"][0]["name"] == "Максим"
    verdict.assert_not_called()


# @verifies REQ-CAST-007
# @verifies REQ-CAST-009
@pytest.mark.parametrize("alternative,owner", [("Нина", "P1"), ("Вера", "P3")])
def test_disputed_even_with_two_strong_claims(alternative: str, owner: str) -> None:
    segments = [
        Segment(segmentId=f"s{i}", text=t, startMs=i * 10000, endMs=i * 10000 + 1000)
        for i, t in enumerate(("Я Вера.", "Вера, привет!", f"Я {alternative}."))
    ]
    claims = []
    for i, (p, speaker, name) in enumerate(
        [("P1", "P1", "Вера"), ("P1", "P2", "Вера"), (owner, owner, alternative)]
    ):
        item = {
            "subject": p,
            "speaker": speaker,
            "addressee": "P1" if i == 1 else "",
            "name": name,
            "segmentId": segments[i]["segmentId"],
            "timeMs": segments[i]["startMs"],
            "reason": "Основание.",
        }
        claims.append((item, i != 2))
    verdict = Mock(return_value=True)
    result = names._resolve({"P1", "P2", "P3"}, claims, segments, verdict)
    assert not any(group["name"] for group in result.values())
    assert all(
        item["conflict"] for group in result.values() for item in group["evidence"]
    )
    verdict.assert_not_called()


def test_stop_and_truncated_reply_are_not_empty_success() -> None:
    server, stop = Mock(), Event()
    server.chat.return_value = {
        "choices": [{"finish_reason": "length", "message": {"content": '{"rows":[]}'}}]
    }
    with pytest.raises(ServerError):
        name_model.select(server, stop, [], 0, 1)
    stop.set()
    with pytest.raises(Cancelled):
        name_model.select(server, stop, [], 0, 1)
    server.chat.assert_called_once()


# @verifies REQ-CAST-007
@pytest.mark.parametrize(
    "answer", ["Вера.", "Кажется, Вера.", "Я думаю, Вера.", "Вера, наверное."]
)
def test_name_of_missing_person_is_not_an_address(answer: str) -> None:
    segments = [
        Segment(segmentId="s1", text="Кто пропал?", startMs=0, endMs=1000),
        Segment(segmentId="s2", text=answer, startMs=1000, endMs=2000),
    ]
    frames = {"f1": (0, {"P1": "YWJj"}), "f2": (1, {"P2": "ZGVm"})}
    row = {
        "name": "Вера",
        "kind": "address",
        "speaker": "P2",
        "addressee": "P1",
        "frameId": "f1",
    }
    assert not name_model.literal(answer, "Вера", "address")
    assert names._evidence(row, segments, 1, frames, {0: "P1", 1: "P2"}) is None


# @verifies REQ-CAST-009
@pytest.mark.parametrize("other", ["", "P3"])
def test_merge_partial_roles_but_preserve_conflict(other: str) -> None:
    intro = {
        "subject": "P1",
        "name": "Вера",
        "segmentId": "s1",
        "speaker": "P1",
        "addressee": other,
        "timeMs": 0,
        "reason": "Представление.",
        "conflict": False,
    }
    second = intro | {"addressee": "P2"}
    for pair in ((intro, second), (second, intro)):
        group = names._resolve({"P1"}, [(item, True) for item in pair], [], Mock())[
            "P1"
        ]
        (source,) = group["evidence"]
        assert source["addressee"] == ("" if other else "P2")
        assert source["conflict"] == bool(other)
        assert not group["name"]


# @verifies REQ-CAST-007
def test_repeated_meeting_does_not_hide_independent_address() -> None:
    segments = []
    claims = []
    for i, t in enumerate([0, 10000, 11000, 20000]):
        text = ["Я Вера.", "Вера, привет!", "Вера, ты здесь?", "Очень приятно, Вера."][
            i
        ]
        segment = Segment(segmentId=f"s{i}", text=text, startMs=t, endMs=t + 1000)
        segments.append(segment)
        item = {
            "subject": "P1",
            "name": "Вера",
            "segmentId": segment["segmentId"],
            "speaker": "P2" if i else "P1",
            "addressee": "P1" if i else "",
            "timeMs": t,
            "reason": "Основание.",
            "conflict": False,
        }
        claims.append((item, True))
    # s3 — повтор знакомства; s1, а не последняя s2, подтверждает имя.
    verdict = Mock(side_effect=lambda intro, address: address["segmentId"] == "s1")
    group = names._resolve({"P1", "P2"}, claims * 2, segments, verdict)["P1"]
    assert group["name"] == "Вера"
    assert [call.args[1]["segmentId"] for call in verdict.call_args_list] == [
        "s3",
        "s1",
    ]
    assert len(group["evidence"]) == 4
    meeting = [
        Segment(segmentId=f"m{i}", text=text, startMs=i * 1000, endMs=i * 1000 + 500)
        for i, text in enumerate(
            ["Я забыла представиться.", "Лиза.", "А, Вера.", "Очень приятно, Вера."]
        )
    ]
    other = {"name": "", "evidence": []}
    names._review_exchanges(
        {"P1": group, "P2": other},
        meeting,
        {0: name_model.exchange(meeting)},
        {1: {"P1": ("f1", "YWJj")}, 2: {"P2": ("f2", "ZGVm")}},
    )
    assert group["name"] == "Вера" and len(group["evidence"]) == 7
    assert not other["name"] and len(other["evidence"]) == 3


# @verifies REQ-CAST-007
@pytest.mark.parametrize(
    "index,text",
    [
        (0, "Он забыл представиться."),
        (0, "Кто пропал?"),
        (1, "Лиза её зовут."),
        (1, "«Лиза»."),
        (2, "А кто пропал?"),
        (3, "Очень приятно, Лиза."),
    ],
)
def test_not_an_exchange(index: int, text: str) -> None:
    lines = ["Я забыла представиться.", "Лиза.", "А, Вера.", "Очень приятно, Вера."]
    lines[index] = text
    assert not name_model.exchange(
        [
            Segment(segmentId=f"s{i}", text=t, startMs=i * 1000, endMs=i * 1000 + 500)
            for i, t in enumerate(lines)
        ]
    )
