from threading import Event
from unittest.mock import Mock

import pytest

from backend.cast import name_model, names
from backend.contracts.generation import Segment
from backend.inference.server import Cancelled, ServerError


# @verifies REQ-CAST-007
# @verifies REQ-CAST-009
@pytest.mark.parametrize(
    "intro,form,address,reply,expected",
    [
        ("Меня зовут Аня.", "Аня", "Аня", "Я не Аня.", ""),
        ("Меня зовут Аня.", "Аня", "Аня", "Вы ошиблись, я не Аня.", ""),
        ("Меня зовут Аня.", "Аня", "Аня", "Ошибка. Меня не зовут Аня.", ""),
        (
            "Меня зовут Аня.",
            "Аня",
            "Аня",
            "Да, я здесь. Она сказала: „Я не Аня“",
            "Аня",
        ),
        (
            "Меня зовут Аня.",
            "Аня",
            "Аня",
            "Она сказала: «Да». Вы ошиблись, я не Аня.",
            "",
        ),
        ("Меня зовут Аня.", "Аня", "Аня", "Я не „Аня“.", ""),
        ("Меня зовут Анна, зовите меня Аня.", "Анна", "Аня", "Меня не зовут Аня!", ""),
        ("Меня зовут Анна, зовите меня Аня.", "Анна", "Аня", "Нет, я не Анна.", ""),
        ("Я Вера.", "Вера", "Вера", "Нет, я приду немного позже.", "Вера"),
        ("Я Учитель, зовите меня Аня.", "Учитель", "Аня", "Да.", ""),
        ("Я Учитель, зовите меня Аня.", "Учитель", "Учитель", "Да.", ""),
        ("Я Анна, зовите меня Аня.", "Анна", "Аня", "Да.", ""),
        ("Моё имя Анна, можно просто Аня.", "Анна", "Аня", "Да.", "Анна"),
    ],
)
def test_name_denial_and_explicit_variant(
    intro: str, form: str, address: str, reply: str, expected: str
) -> None:
    segments = [
        Segment(segmentId=f"s{i}", startMs=t, endMs=t + 500, text=text)
        for i, (t, text) in enumerate(
            [
                (0, intro),
                (8000, f"{address}, ты здесь?"),
                (8700, reply),
                (16000, f"{address}, ты дома?"),
                (16700, "Да, дома."),
            ]
        )
    ]
    speaking = {0: "P1", 1: "P2", 2: "P1", 3: "P2", 4: "P1"}
    frames = {f"f{i}": (i, {p: "abc"}) for i, p in speaking.items()}
    claims = []
    for i in [0, 1, 3]:
        row = {
            "kind": "address" if i else "self",
            "name": address if i else form,
            "speaker": speaking[i],
            "addressee": "P1" if i else "",
            "frameId": f"f{i + 1}" if i else "f0",
        }
        claim = names._evidence(row, segments, i, frames, speaking)
        assert claim
        claims.append(claim)
    ambiguous = intro.startswith("Я ") and "зовите меня" in intro
    assert claims[0][1] == (not ambiguous) and claims[2][1]
    independent = Mock(return_value=True)
    group = names._resolve({"P1", "P2"}, claims, segments, independent)["P1"]
    assert group["name"] == expected
    assert independent.called == bool(expected)
    first, response, other = group["evidence"]
    assert first["text"] == intro and first["name"] == form
    if not expected and not ambiguous:
        if address in reply:
            assert not claims[1][1]
        assert response["denialText"] == reply
        assert response["denialSegmentId"] == "s2"
        assert all(
            r["conflict"] and r["conflictSegmentIds"] == ["s2"]
            for r in (first, response, other)
        )
    else:
        assert not response["conflict"] and claims[1][1]


# @verifies REQ-CAST-007
@pytest.mark.parametrize(
    "text", ["Моя семья не Аня.", "Я не Аня-Мария.", "Я не Аняша."]
)
def test_denial_requires_complete_words(text: str) -> None:
    assert not name_model.denies(text, "Аня")


# @verifies REQ-CAST-007
@pytest.mark.parametrize("quotes", ["„“", "«»", '""', "“”"])
def test_quoted_denial_is_not_the_addressees_reply(quotes: str) -> None:
    left, right = quotes[0], quotes[1]
    quoted = f"Она сказала: {left}Вы ошиблись, я не Аня{right}."
    assert not name_model.denies(f"Да, я здесь. {quoted}", "Аня")
    assert name_model.denies(f"{quoted} Я не Аня.", "Аня")
    assert name_model.denies(f"Нет, я не {left}Аня{right}.", "Аня")
    assert not name_model.denies(f"Я {left}повторяю{right} не Аня.", "Аня")


# @verifies REQ-CAST-007
@pytest.mark.parametrize("form", ["Анна", "Аня"])
def test_separate_presentation_after_ambiguous_role(form: str) -> None:
    segments = [
        Segment(segmentId=f"s{i}", startMs=t, endMs=t + 500, text=text)
        for i, (t, text) in enumerate(
            [
                (0, "Я Анна, зовите меня Аня."),
                (8000, f"Меня зовут {form}."),
                (16000, f"{form}, ты здесь?"),
                (16700, "Да."),
            ]
        )
    ]
    speaking = {0: "P1", 1: "P1", 2: "P2", 3: "P1"}
    frames = {f"f{i}": (i, {p: "abc"}) for i, p in speaking.items()}
    claims = []
    for i, name in enumerate(["Анна", form, form]):
        row = {
            "kind": "address" if i == 2 else "self",
            "speaker": speaking[i],
            "name": name,
            "addressee": "P1" if i == 2 else "",
            "frameId": "f3" if i == 2 else f"f{i}",
        }
        claim = names._evidence(row, segments, i, frames, speaking)
        assert claim and claim[1] == (i != 0)
        claims.append(claim)
    group = names._resolve({"P1", "P2"}, claims, segments, Mock(return_value=True))[
        "P1"
    ]
    assert group["name"] == form
    first, second, address = group["evidence"]
    assert first["variant"] == "Аня" and first["ambiguousIntroduction"]
    assert "addressSegmentId" not in first
    assert address["introSegmentId"] == second["segmentId"] == "s1"


# @verifies REQ-CAST-007
@pytest.mark.parametrize("role", ["Мама", "Папа", "Брат", "Сестра", "Отец", "Сынок"])
def test_family_role_is_not_a_name(role: str) -> None:
    assert name_model.kinship(f"{role}, ты дома?") == [role]
    assert not name_model.literal(f"Я {role}.", role, "self")
    assert not name_model.literal(f"{role}, ты дома?", role, "address")
    assert not name_model.literal(f"Я Анна, зовите меня {role}.", "Анна", "self")


# @verifies REQ-CAST-007
# @verifies REQ-CAST-009
@pytest.mark.parametrize("opening", ["Я Александра", "Меня зовут Александра"])
def test_explicit_variant_and_namesake(opening: str) -> None:
    segments = [
        Segment(segmentId=f"s{i}", startMs=t, endMs=t + 500, text=text)
        for i, (t, text) in enumerate(
            [
                (0, f"{opening}, можно просто Саша."),
                (8000, "Саша, ты дома?"),
                (8700, "Да."),
                (16000, "Я Саша."),
            ]
        )
    ]
    speaking = {0: "P1", 1: "P2", 2: "P1", 3: "P3"}
    frames = {f"f{i}": (i, {p: "abc"}) for i, p in speaking.items()}
    candidates = {0: [{"name": "Александра", "kind": "self", "segmentId": "s0"}]}
    name_model.addresses(segments, candidates, Event())
    assert candidates[1][0]["name"] == "Саша"
    claims = []
    for i, row in [
        (0, candidates[0][0]),
        (1, candidates[1][0]),
        (3, {"name": "Саша", "kind": "self"}),
    ]:
        claim = names._evidence(
            dict(
                row,
                frameId="f2" if i == 1 else f"f{i}",
                speaker=speaking[i],
                addressee="P1" if i == 1 else "",
            ),
            segments,
            i,
            frames,
            speaking,
        )
        assert claim and claim[1] == (i != 0 or opening == "Меня зовут Александра")
        claims.append(claim)
    verdict = Mock(return_value=True)
    result = names._resolve(set(speaking.values()), claims, segments, verdict)
    verdict.assert_not_called()
    assert not any(g["name"] for g in result.values())
    assert all(r["conflict"] for g in result.values() for r in g["evidence"])
    assert result["P1"]["evidence"][0]["conflictingIds"] == ["P3"]
    assert result["P3"]["evidence"][0]["conflictingIds"] == ["P1"]


# @verifies REQ-CAST-009
def test_conflicting_visible_speaker_retains_source() -> None:
    segment = Segment(segmentId="s17", startMs=0, endMs=500, text="Я Анна.")
    row = {
        "kind": "self",
        "name": "Анна",
        "speaker": "P1",
        "addressee": "",
        "frameId": "f1",
    }
    claim = names._evidence(
        row, [segment], 0, {"f1": (0, {"P1": "abc", "P2": "def"})}, {0: "P2"}
    )
    assert claim and not claim[1]
    item = claim[0]
    assert item["conflict"] and item["segmentId"] == "s17"
    assert item["speaker"] == "P2" and item["subject"] == "P1"


# @verifies REQ-CAST-007
def test_repeated_introduction_without_address_stays_id() -> None:
    segments = [
        Segment(segmentId=f"s{i}", startMs=t, endMs=t + 500, text="Я Анна.")
        for i, t in enumerate([0, 9000])
    ]
    claims = []
    for i in range(2):
        row = {
            "kind": "self",
            "name": "Анна",
            "speaker": "P1",
            "addressee": "",
            "frameId": f"f{i}",
        }
        claim = names._evidence(
            row, segments, i, {f"f{i}": (i, {"P1": "abc"})}, {i: "P1"}
        )
        assert claim and claim[1]
        claims.append(claim)
    verdict = Mock(return_value=True)
    group = names._resolve({"P1"}, claims * 3, segments, verdict)["P1"]
    assert not group["name"]
    assert [r["segmentId"] for r in group["evidence"]] == ["s0", "s1"]
    verdict.assert_not_called()


# @verifies REQ-CAST-007
@pytest.mark.parametrize(
    "form", ["врач", "Врач", "Доктор", "не Анна", "твоя тётушка", "Тётушка", "Не Анна"]
)
def test_alias_requires_personal_name(form: str) -> None:
    text = f"Я {form}, зовите меня Аня."
    assert name_model.variant(text, form) is None
    assert not name_model.literal(text, form, "self")
    assert not name_model.literal(text, "Аня", "self")


# @verifies REQ-CAST-007
def test_question_before_address_does_not_confirm_addressee() -> None:
    segments = [
        Segment(segmentId=f"s{i}", startMs=i * 1000, endMs=i * 1000 + 800, text=text)
        for i, text in enumerate(
            ["Кто со мной поедет?", "С тобой поедет, кажется, Вера."]
        )
    ]
    assert not name_model.literal(segments[1]["text"], "Вера", "address")
    segments[1]["text"] = "Вера, ты здесь?"
    row = {
        "kind": "address",
        "name": "Вера",
        "speaker": "P2",
        "addressee": "P1",
        "frameId": "f1",
    }
    frames = {"f1": (0, {"P1": "abc"}), "f2": (1, {"P2": "def"})}
    claim = names._evidence(row, segments, 1, frames, {0: "P1", 1: "P2"})
    assert claim and not claim[1] and "replySegmentId" not in claim[0]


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
        if kind == "address":
            assert claim[0]["replySegmentId"] == segments[2]["segmentId"]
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
