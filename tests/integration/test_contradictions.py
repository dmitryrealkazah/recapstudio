import json
from contextlib import nullcontext
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import Dialogue, SpeechSource, StoryEvent
from backend.generation import contradictions, dialogue, event_roles
from backend.generation.audit import apply, validate
from backend.generation.audit_model import _Audit
from backend.generation.story_frames import StoryBatch, StoryFrame
from backend.inference.local_api import Target
from backend.inference.server import Cancelled, ContextOverflow, ServerError
from tests.integration.test_audit_model import _MODEL
from tests.integration.test_dialogue_flow import answer, speech


def batches(cut: bool = False) -> object:
    still = StoryBatch((StoryFrame("f0", 0, b"0"),), (), 0, 100)
    frames = tuple(
        StoryFrame(f"f{i}", i * 100, bytes([i]), cut and i == 5, 3) for i in range(3, 6)
    )
    return nullcontext((2, iter([still, StoryBatch(frames, (), 100, 900)])))


def story() -> Dialogue:
    return Dialogue(
        dialogueId="d",
        transcriptId="t1",
        mode="multimodal",
        lines=[],
        events=[
            {
                "eventId": "v",
                "segmentIds": [],
                "text": "Видимый итог",
                "frames": [{"frameId": "f5", "timeMs": 500}],
            },
        ],
    )


def observation(clear: bool = True) -> dict[str, object]:
    return answer(rows=[{"n": 1, "fact": "Предмет переместился.", "clear": clear}])


def conflict(ref: int = 1) -> dict[str, object]:
    return {
        "n": 1,
        "refs": [ref],
        "status": "conflict",
        "reason": "Видно начало",
        "text": "Предмет переместился.",
    }


# @verifies REQ-AUDIT-005
# @verifies REQ-CAST-012
def test_sources_before_comparison_and_independent_roles() -> None:
    transcript = speech("Саша, я думаю, что он ушёл.", "Я знаю.")
    sources: dict[str, SpeechSource] = {}
    for i, segment in enumerate(transcript["segments"], 1):
        sources[segment["segmentId"]] = SpeechSource(
            **segment,
            basis="direct" if i == 1 else "profile",
            faceId=f"p{i}",
            name=f"Имя{i}",
            reason="Голос",
            frameIds=["f30"] if i == 1 else [],
        )
    original = story()
    original["mode"] = "characters"
    original["voiceModel"] = "tracks"
    original["events"][0]["speakers"] = []
    original["events"].append(
        {
            "eventId": "s",
            "segmentIds": ["s1"],
            "speakers": [sources["s1"]],
            "text": "Готовая гипотеза",
        }
    )
    for event in original["events"]:
        event["roles"] = event_roles.speech_roles(event)
    with (
        patch.object(contradictions, "story_batches", return_value=batches(True)),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            observation(),
            answer(
                rows=[
                    {"end": 1, "fact": "Имя1 предположил уход.", "clear": True},
                    {"end": 2, "fact": "Знание", "clear": False},
                ]
            ),
            answer(
                rows=[
                    conflict(),
                    {
                        "n": 2,
                        "refs": [2],
                        "status": "conflict",
                        "reason": "Высказано предположение",
                        "text": "Имя1 предположил уход.",
                    },
                    {
                        "n": 3,
                        "refs": [],
                        "status": "missing",
                        "reason": "Не упомянуто",
                        "text": "Знал.",
                    },
                ]
            ),
        ]
        progress = Mock()
        rows = contradictions.generate(
            Mock(), original, transcript, sources, {"events": _MODEL}, Event(), progress
        )
    assert [c.args[0] for c in connect.call_args_list] == [_MODEL, None]
    visual, words, compare = [c.args[0]["messages"] for c in chat.call_args_list]
    parts = visual[1]["content"]
    assert json.loads(parts[0]["text"]) == {
        "series": [["f3", "f4", "f5"]],
        "cutsBefore": ["f5"],
    }
    assert [p["image_url"]["url"].split(",")[1] for p in parts[2::2]] == [
        "Aw==",
        "BA==",
        "BQ==",
    ]
    assert "кто первым" in visual[0]["content"] and "предмет" in visual[0]["content"]
    assert "Саша" not in str(parts) and "Готовая гипотеза" not in str((parts, words))
    assert "Видимый итог" not in str((parts, words))
    assert json.loads(words[1]["content"])["speakers"] == {
        "1": sources["s1"],
        "2": sources["s2"],
    }
    data = json.loads(compare[1]["content"])
    assert [r["allowed"] for r in data["observations"]] == [[1], [2], []]
    assert data["events"][1]["roles"]["speaker"][0]["confirmed"]
    assert data["events"][0]["frames"] == original["events"][0]["frames"]
    assert "адресата" in compare[0]["content"] and "подозрение" in compare[0]["content"]
    assert [row["status"] for row in rows] == ["uncertain", "conflict", "uncertain"]
    assert (
        rows[0]["cutsBefore"] == ["f5"]
        and rows[0]["segmentIds"] == []
        and not rows[0]["text"]
    )
    assert rows[2]["text"] == ""
    progress.assert_called_with(8, 8)
    with pytest.raises(ValueError):
        apply(
            original,
            transcript,
            rows,
            [{"index": 0, "action": "accept"}],
            "bad",
            contradictions=True,
            sources=sources,
        )


# @verifies REQ-AUDIT-005
# @verifies REQ-GEN-005
@pytest.mark.parametrize("missing", [True, False])
def test_silent_motion_proposal_and_explicit_copy(missing: bool) -> None:
    original = story()
    transcript = speech()
    entry = conflict()
    if missing:
        entry.update(status="missing", refs=[])
    with (
        patch.object(contradictions, "story_batches", return_value=batches()),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [observation(), answer(rows=[entry])]
        rows = contradictions.generate(
            Mock(), original, transcript, {}, {}, Event(), Mock()
        )
    assert rows[0]["checkedIds"] == ["v"]
    assert rows[0]["status"] == entry["status"]
    assert rows[0]["text"] == entry["text"] == rows[0]["fact"]
    copy = apply(
        original,
        transcript,
        rows,
        [{"index": 0, "action": "accept", "text": "Ручная правка"}],
        "new",
        contradictions=True,
    )
    assert original == story() and len(copy["events"]) == 1 + int(missing)
    edited = copy["events"][0]
    assert edited["text"] == "Ручная правка" and not edited["segmentIds"]
    assert [f["timeMs"] for f in edited["frames"]] == [300, 400, 500]
    rows[0]["checkedIds"] = ["other"]
    with pytest.raises(ValueError):
        validate(rows, original, transcript, contradictions=True)


# @verifies REQ-AUDIT-005
@pytest.mark.parametrize("missing", [True, False])
def test_visual_disagreement_cannot_be_accepted(missing: bool) -> None:
    fact = "Предмет переместился вправо."
    entry = dict(conflict(), text="Предмет переместился влево.")
    if missing:
        entry.update(status="missing", refs=[])
    with (
        patch.object(contradictions, "story_batches", return_value=batches()),
        patch.object(dialogue, "connect") as connect,
    ):
        connect.return_value.__enter__.return_value.chat.side_effect = [
            answer(rows=[{"n": 1, "fact": fact, "clear": True}]),
            answer(rows=[entry]),
        ]
        rows = contradictions.generate(
            Mock(), story(), speech(), {}, {}, Event(), Mock()
        )
    assert rows[0]["fact"] == fact and rows[0]["frames"]
    assert rows[0]["status"] == "uncertain" and rows[0]["text"] == ""
    assert "расходится" in rows[0]["reason"]
    with pytest.raises(ValueError, match="нет предложения"):
        apply(
            story(),
            speech(),
            rows,
            [{"index": 0, "action": "accept"}],
            "bad",
            contradictions=True,
        )


# @verifies REQ-AUDIT-005
@pytest.mark.parametrize("status", ["covered", "merged"])
@pytest.mark.parametrize(
    "basis", ["unknown", "profile", "role_only", "role_profile", None]
)
def test_unsupported_speaker_cannot_be_hidden_by_coverage(
    status: str, basis: str | None
) -> None:
    transcript = speech("Когда вернётесь?")
    original = story()
    sources: dict[str, SpeechSource] = {}
    event = StoryEvent(
        eventId="e47",
        segmentIds=["s1"],
        text="Олег спросил Аню о возвращении."
        if basis
        else "Прозвучал вопрос о возвращении.",
    )
    if basis == "role_only":
        original["mode"] = "characters"
        event["roles"] = event_roles.speech_roles(event)
        assert event["roles"]["speaker"][0]["basis"] == "unknown"
    elif basis:
        original["mode"] = "characters"
        profile = basis in ("profile", "role_profile")
        source = SpeechSource(
            **transcript["segments"][0],
            basis="profile" if profile else "unknown",
            faceId="p1" if profile else "",
            name="Олег" if profile else "",
            reason="Нет прямой опоры",
            frameIds=[],
        )
        event["speakers"] = [source]
        if basis == "role_profile":
            event["roles"] = event_roles.speech_roles(event)
        else:
            sources["s1"] = source
    original["events"] = [event]
    with (
        patch.object(
            contradictions, "story_batches", return_value=nullcontext((0, iter([])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            answer(rows=[{"end": 1, "fact": event["text"], "clear": True}]),
            answer(
                rows=[
                    {
                        "n": 1,
                        "refs": [1],
                        "status": status,
                        "text": "",
                        "reason": "Есть вопрос",
                    }
                ]
            ),
        ]
        rows = contradictions.generate(
            Mock(), original, transcript, sources, {}, Event(), Mock()
        )
    assert rows[0]["status"] == ("uncertain" if basis else status)
    assert rows[0]["eventIds"] == ["e47"] and not rows[0]["text"]
    if basis:
        assert "не подтверждён" in rows[0]["reason"]


# @verifies REQ-AUDIT-005
# @verifies REQ-CAST-012
@pytest.mark.parametrize("name", ["Лев", ""])
def test_visual_conflict_cannot_erase_frame_actor(name: str) -> None:
    original = story()
    original["mode"] = "characters"
    event = original["events"][0]
    event["text"] = f"{name or 'Мужчина'} переместил предмет."
    event["roles"] = event_roles.speech_roles(event)
    event["roles"]["actor"].append(
        {
            "basis": "frame",
            "sourceId": "f5",
            "faceId": "p1",
            "name": name,
            "quote": "",
            "confirmed": False,
        }
    )
    with (
        patch.object(contradictions, "story_batches", return_value=batches()),
        patch.object(dialogue, "connect") as connect,
    ):
        connect.return_value.__enter__.return_value.chat.side_effect = [
            observation(),
            answer(rows=[conflict()]),
        ]
        rows = contradictions.generate(
            Mock(), original, speech(), {}, {}, Event(), Mock()
        )
    assert rows[0]["status"] == "uncertain" and not rows[0]["text"]
    assert "Исполнитель" in rows[0]["reason"] and rows[0]["eventIds"] == ["v"]
    with pytest.raises(ValueError, match="нет предложения"):
        apply(
            original,
            speech(),
            rows,
            [{"index": 0, "action": "accept"}],
            "bad",
            contradictions=True,
        )


# @verifies REQ-AUDIT-005
@pytest.mark.parametrize("status", ["covered", "merged"])
@pytest.mark.parametrize("support", ["adjacent", "overlap", "frame", "outside"])
def test_nearby_event_is_not_itself_coverage(status: str, support: str) -> None:
    transcript = speech("Я приехал.", "Я позвонил.")
    transcript["segments"][1]["startMs"] = 3799 if support == "overlap" else 3800
    original = story()
    event = StoryEvent(eventId="e92", segmentIds=["s1"], text="Приехал.")
    if support in ("frame", "outside"):
        event["frames"] = [
            {"frameId": "f95", "timeMs": 3800 if support == "frame" else 3799}
        ]
    original["events"] = [event]
    with (
        patch.object(
            contradictions, "story_batches", return_value=nullcontext((0, iter([])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            answer(
                rows=[
                    {"end": 1, "fact": "Приезд", "clear": True},
                    {"end": 2, "fact": "Звонок", "clear": True},
                ]
            ),
            answer(
                rows=[
                    {
                        "n": i,
                        "refs": [1],
                        "status": status,
                        "text": "",
                        "reason": "Есть событие",
                    }
                    for i in (1, 2)
                ]
            ),
        ]
        first, second = contradictions.generate(
            Mock(), original, transcript, {}, {}, Event(), Mock()
        )
    assert first["status"] == status
    assert second["checkedIds"] == second["eventIds"] == ["e92"]
    assert second["status"] == (
        status if support in ("frame", "overlap") else "uncertain"
    )
    if second["status"] == "uncertain":
        assert "нет опоры во время" in second["reason"]
    rules = chat.call_args.args[0]["messages"][0]["content"]
    assert "events.n" in rules and "не eventId" in rules and "refs=[]" in rules


# @verifies REQ-AUDIT-005
@pytest.mark.parametrize("status", ["covered", "merged"])
@pytest.mark.parametrize(
    ("text", "refs", "expected"),
    [
        ("Сделано объявление.", [1], False),
        ("Павел Орлов объявил старт.", [1], False),
        ("Иван Орловский объявил старт.", [1], False),
        ("Иван Орлов-Серов объявил старт.", [1], False),
        ("Старт объявил ИВАН ОРЛОВ.", [1], True),
        ("Сделано объявление.", [1, 2], True),
    ],
)
def test_direct_speaker_name_in_selected_events(
    status: str, text: str, refs: list[int], expected: bool
) -> None:
    transcript = speech("Объявляю старт.")
    source = SpeechSource(
        **transcript["segments"][0],
        basis="direct",
        faceId="p1",
        name="Иван Орлов",
        reason="Видно лицо",
        frameIds=["f75"],
    )
    original = story()
    original["mode"] = "characters"
    original["events"] = [
        StoryEvent(eventId=f"e{i}", segmentIds=["s1"], speakers=[source], text=t)
        for i, t in enumerate((text, "Иван Орлов объявил старт."), 1)
    ]
    with (
        patch.object(
            contradictions, "story_batches", return_value=nullcontext((0, iter([])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        connect.return_value.__enter__.return_value.chat.side_effect = [
            answer(
                rows=[{"end": 1, "fact": "Иван Орлов объявил старт.", "clear": True}]
            ),
            answer(
                rows=[
                    {
                        "n": 1,
                        "status": status,
                        "refs": refs,
                        "text": "",
                        "reason": "Есть объявление",
                    }
                ]
            ),
        ]
        (row,) = contradictions.generate(
            Mock(), original, transcript, {"s1": source}, {}, Event(), Mock()
        )
    assert row["status"] == (status if expected else "uncertain")
    assert not row["text"]
    if not expected:
        assert (
            "нет имени «Иван Орлов»" in row["reason"] and "кто говорит" in row["reason"]
        )


# @verifies REQ-AUDIT-005
@pytest.mark.parametrize("status", ["covered", "merged"])
def test_speaker_name_cannot_come_from_disjoint_selected_event(status: str) -> None:
    transcript = speech("Объявляю старт.", "Иван Орлов, подождите!")
    transcript["segments"][1]["startMs"] = 3900
    source = SpeechSource(
        **transcript["segments"][0],
        basis="direct",
        faceId="p1",
        name="Иван Орлов",
        reason="Видно лицо",
        frameIds=["f75"],
    )
    original = story()
    original["mode"] = "characters"
    original["events"] = [
        StoryEvent(
            eventId="e1", segmentIds=["s1"], speakers=[source], text="Объявлен старт."
        ),
        StoryEvent(eventId="e2", segmentIds=["s2"], text="Иван Орлов услышал просьбу."),
    ]
    with (
        patch.object(
            contradictions, "story_batches", return_value=nullcontext((0, iter([])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        connect.return_value.__enter__.return_value.chat.side_effect = [
            answer(
                rows=[
                    {"end": 1, "fact": "Иван Орлов объявил старт.", "clear": True},
                    {"end": 2, "fact": "Просьба подождать.", "clear": True},
                ]
            ),
            answer(
                rows=[
                    {
                        "n": 1,
                        "status": status,
                        "refs": [1, 2],
                        "text": "",
                        "reason": "Есть объявление",
                    },
                    {
                        "n": 2,
                        "status": "covered",
                        "refs": [2],
                        "text": "",
                        "reason": "Есть просьба",
                    },
                ]
            ),
        ]
        first, second = contradictions.generate(
            Mock(), original, transcript, {"s1": source}, {}, Event(), Mock()
        )
    assert first["eventIds"] == ["e1", "e2"] and first["status"] == "uncertain"
    assert "нет имени «Иван Орлов»" in first["reason"] and "фразы s1" in first["reason"]
    assert not first["text"] and second["status"] == "covered"


# @verifies REQ-AUDIT-005
# @verifies REQ-GEN-017
@pytest.mark.parametrize("status", ["covered", "merged"])
@pytest.mark.parametrize(
    ("cuts", "anchors", "missing"),
    [
        ([3], [[5]], ""),
        ([5], [[5]], "начала"),
        ([5], [[2, 5]], "начала"),
        ([5], [[3, 7]], "результата"),
        ([5], [[3, 5]], ""),
        ([3, 5], [[3], [6]], ""),
        ([4, 6], [[3], [6]], "начала"),
        ([4, 6], [[3], [5], [6]], ""),
    ],
)
def test_visual_coverage_needs_frames_across_internal_cuts(
    status: str, cuts: list[int], anchors: list[list[int]], missing: str
) -> None:
    batch = StoryBatch(
        tuple(StoryFrame(f"f{i}", 100 * i, b"png", i in cuts, 3) for i in range(3, 7)),
        (),
        300,
        700,
    )
    original = story()
    original["events"] = [
        StoryEvent(
            eventId=f"e{i}",
            segmentIds=[],
            frames=[{"frameId": f"f{j}", "timeMs": 100 * j} for j in points],
            text="Движение.",
        )
        for i, points in enumerate(anchors, 1)
    ]
    refs = list(range(1, len(anchors) + 1))
    with (
        patch.object(
            contradictions,
            "story_batches",
            return_value=nullcontext((1, iter([batch]))),
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        connect.return_value.__enter__.return_value.chat.side_effect = [
            observation(),
            answer(
                rows=[
                    {
                        "n": 1,
                        "status": status,
                        "refs": refs,
                        "text": "",
                        "reason": "Есть движение",
                    }
                ]
            ),
        ]
        (row,) = contradictions.generate(
            Mock(), original, speech(), {}, {}, Event(), Mock()
        )
    assert row["status"] == ("uncertain" if missing else status)
    assert row["eventIds"] == [f"e{i}" for i in refs] and not row["text"]
    if missing:
        assert missing in row["reason"]


# @verifies REQ-AUDIT-005
@pytest.mark.parametrize(
    ("frame_id", "time_ms", "expected"),
    [
        ("f15", 600, "uncertain"),
        ("f15", 400, "uncertain"),
        ("f10", 600, "uncertain"),
        ("f10", 400, "merged"),
    ],
)
def test_sparse_series_requires_exact_anchor_before_cut(
    frame_id: str, time_ms: int, expected: str
) -> None:
    batch = StoryBatch(
        (
            StoryFrame("f10", 400, b"png", False, 10),
            StoryFrame("f20", 800, b"png", True, 10),
        ),
        (),
        400,
        900,
    )
    original = story()
    original["events"][0]["frames"] = [
        {"frameId": frame_id, "timeMs": time_ms},
        {"frameId": "f20", "timeMs": 800},
    ]
    with (
        patch.object(
            contradictions,
            "story_batches",
            return_value=nullcontext((1, iter([batch]))),
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        connect.return_value.__enter__.return_value.chat.side_effect = [
            observation(),
            answer(
                rows=[
                    {
                        "n": 1,
                        "status": "merged",
                        "refs": [1],
                        "text": "",
                        "reason": "Есть движение",
                    }
                ]
            ),
        ]
        (row,) = contradictions.generate(
            Mock(), original, speech(), {}, {}, Event(), Mock()
        )
    assert row["status"] == expected
    if expected == "uncertain":
        assert "склейки перед кадром f20" in row["reason"]
        assert "800" not in row["reason"]


# @verifies REQ-AUDIT-005
def test_foreign_ref_context_and_cancel() -> None:
    with (
        patch.object(contradictions, "story_batches", side_effect=lambda *_: batches()),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        wrong = answer(rows=[conflict(2)])
        chat.side_effect = [observation(), wrong, wrong]
        with pytest.raises(ServerError):
            contradictions.generate(Mock(), story(), speech(), {}, {}, Event(), Mock())
        assert chat.call_count == 3
        with (
            patch.object(dialogue._Budget, "input_budget", return_value=1),
            pytest.raises(ContextOverflow),
        ):
            contradictions.generate(Mock(), story(), speech(), {}, {}, Event(), Mock())
        assert chat.call_count == 3
        stop = Event()
        with pytest.raises(Cancelled):
            contradictions.generate(
                Mock(), story(), speech(), {}, {}, stop, lambda *_: stop.set()
            )
        assert chat.call_count == 3


# @verifies REQ-AUDIT-005
# @verifies REQ-CAST-006
def test_question_and_unknown_cannot_be_promoted_to_certain_correction() -> None:
    transcript = speech(
        "Стажёр запустил станок?", "Мастер, это я включила мотор.", "Уже поздно."
    )
    original = story()
    original["mode"] = "characters"
    original["voiceModel"] = "tracks"
    sources: dict[str, SpeechSource] = {}
    for i, segment in enumerate(transcript["segments"], 1):
        key = segment["segmentId"]
        sources[key] = SpeechSource(
            **segment,
            basis="direct" if i < 3 else "unknown",
            faceId=f"p{i}" if i < 3 else "",
            name=["Игорь", "Ольга", ""][i - 1],
            frameIds=[f"f{i}"] if i < 3 else [],
            reason="Наблюдение",
        )
        original["events"].append(
            {
                "eventId": str(i),
                "text": ["Пуск", "Мастер признался", "Ольга ответила"][i - 1],
                "segmentIds": [key],
                "speakers": [sources[key]],
            }
        )
    with (
        patch.object(
            contradictions, "story_batches", return_value=nullcontext((0, iter([])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            answer(
                rows=[
                    {"end": i, "fact": fact, "clear": True}
                    for i, fact in enumerate(
                        ["Вопрос о пуске", "Ольга призналась.", "Ответ"], 1
                    )
                ]
            ),
            answer(
                rows=[
                    dict(conflict(i), n=i, text=text)
                    for i, text in enumerate(
                        ["Стажёр запустил.", "Ольга призналась.", "Игорь ответил."], 1
                    )
                ]
            ),
        ]
        rows = contradictions.generate(
            Mock(), original, transcript, sources, {}, Event(), Mock()
        )
    assert [r["text"] for r in rows] == ["", "Ольга призналась.", ""]
    assert [r["status"] for r in rows] == ["uncertain", "conflict", "uncertain"]
    assert "Вопрос" in rows[0]["reason"]
    assert "s2: Ольга" in rows[1]["reason"]
    assert "не подтверждён" in rows[2]["reason"] and "Ольга" not in rows[2]["reason"]
    for request in chat.call_args_list:
        rules = request.args[0]["messages"][0]["content"]
        assert "Вопрос" in rules and "direct" in rules and "первого лица" in rules


# @verifies REQ-AUDIT-005
# @verifies REQ-CAST-006
@pytest.mark.parametrize(
    "case", ["first", "second", "missing", "unnamed", "different", "rewrite"]
)
def test_speech_requires_one_named_direct_source_and_unchanged_observation(
    case: str,
) -> None:
    transcript = (
        speech("Мастер, это я включила мотор.", "Я видел.")
        if case == "different"
        else speech("Мастер, это я включила мотор.")
    )
    original = story()
    original["mode"] = "characters"
    sources: dict[str, SpeechSource] = {}
    for i, segment in enumerate(transcript["segments"], 1):
        if case != "missing":
            sources[segment["segmentId"]] = SpeechSource(
                **segment,
                basis="direct",
                faceId=f"p{i}",
                name="" if case == "unnamed" else "Ольга" if i == 1 else "Игорь",
                frameIds=[f"f{i}"],
                reason="Речь",
            )
    original["events"] = [
        {
            "eventId": "e",
            "segmentIds": [s["segmentId"] for s in transcript["segments"]],
            "text": "Станок заработал.",
        }
    ]
    wrong = "Мастер признался, что включил мотор."
    fact = wrong if case == "first" else "Ольга призналась, что включила мотор."
    text = (
        wrong
        if case == "second"
        else "Ольга распорядилась включить мотор."
        if case == "rewrite"
        else fact
    )
    with (
        patch.object(
            contradictions, "story_batches", return_value=nullcontext((0, iter([])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            answer(
                rows=[{"end": len(transcript["segments"]), "fact": fact, "clear": True}]
            ),
            answer(rows=[dict(conflict(), text=text)]),
        ]
        rows = contradictions.generate(
            Mock(), original, transcript, sources, {}, Event(), Mock()
        )
    assert len(rows) == 1 and rows[0]["status"] == "uncertain" and not rows[0]["text"]
    if case == "different":
        assert "разные говорящие" in rows[0]["reason"]


# @verifies REQ-AUDIT-005
def test_unlinked_phrase_compared_to_frame_and_nearby_phrase() -> None:
    transcript = speech("Я уезжаю.", "Поезд прибыл.")
    transcript["segments"][1]["startMs"] = 3900
    original = story()
    original["events"][0]["frames"] = [{"frameId": "f81", "timeMs": 3240}]
    original["events"].append(
        {"eventId": "near", "text": "Прибытие", "segmentIds": ["s2"]}
    )
    sources = {
        "s1": SpeechSource(
            **transcript["segments"][0],
            basis="direct",
            faceId="p1",
            name="Ира",
            reason="Речь",
            frameIds=["f81"],
        )
    }
    fact = "Ира объявила об отъезде."
    with (
        patch.object(
            contradictions, "story_batches", return_value=nullcontext((0, iter([])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            answer(
                rows=[
                    {"end": 1, "fact": fact, "clear": True},
                    {"end": 2, "fact": "Прибытие", "clear": True},
                ]
            ),
            answer(
                rows=[
                    dict(conflict(), text=fact),
                    {
                        "n": 2,
                        "status": "covered",
                        "refs": [2],
                        "text": "",
                        "reason": "Есть",
                    },
                ]
            ),
        ]
        rows = contradictions.generate(
            Mock(), original, transcript, sources, {}, Event(), Mock()
        )
    data = json.loads(chat.call_args.args[0]["messages"][1]["content"])
    assert data["observations"][0]["allowed"] == [1, 2]
    assert rows[0]["checkedIds"] == ["v", "near"]
    assert rows[0]["status"] == "uncertain" and not rows[0]["text"]
    assert original["events"][0]["segmentIds"] == []


# @verifies REQ-GEN-017
# @verifies REQ-AUDIT-005
@pytest.mark.parametrize("overflow", [True, False])
def test_retry_whole_series_only(overflow: bool) -> None:
    batch = StoryBatch(
        tuple(StoryFrame(f"f{i}", i * 100, b"png", i == 3, i // 3) for i in range(6)),
        (),
        0,
        600,
    )
    server = Mock()
    invalid = answer(rows=[{"n": 2, "fact": "Сбой", "clear": True}])
    server.chat.side_effect = [
        ContextOverflow("Контекст") if overflow else observation(),
        invalid,
        observation(),
        observation(),
    ]
    audit = _Audit(server, dialogue._Budget(), Event())
    rows = contradictions._observe(audit, batch)
    series = [
        json.loads(c.args[0]["messages"][1]["content"][0]["text"])["series"]
        for c in server.chat.call_args_list
    ]
    first, second = ["f0", "f1", "f2"], ["f3", "f4", "f5"]
    assert series == [[first, second], [first], [first], [second]]
    assert [[f["frameId"] for f in r["frames"]] for r in rows] == [first, second]
    assert rows[1]["cutsBefore"] == ["f3"]
    server.chat.reset_mock()
    server.chat.side_effect = [invalid, invalid, invalid]
    with pytest.raises(ServerError, match="Серии движения"):
        contradictions._observe(audit, batch)
    assert server.chat.call_count == 3


# @verifies REQ-AUDIT-005
# @verifies REQ-LLM-002
@pytest.mark.parametrize("external", [False, True])
def test_shared_speech_fits_small_context_without_losing_evidence(
    external: bool,
) -> None:
    phrase = "Показания прибора изменились. " * 36
    transcript = speech(phrase)
    source = SpeechSource(
        **transcript["segments"][0],
        basis="direct",
        faceId="p1",
        name="Ира",
        reason="Видно лицо",
        frameIds=["f75"],
    )
    original = story()
    original["mode"] = "characters"
    original["events"] = []
    for i in range(4):
        event = StoryEvent(
            eventId=f"e{i}",
            segmentIds=["s1"],
            speakers=[source],
            frames=[{"frameId": f"f{75 + i}", "timeMs": 3000 + 40 * i}],
            text=f"Событие {i}",
        )
        event["roles"] = event_roles.speech_roles(event)
        original["events"].append(event)
    target: Target = {**_MODEL, "context": 12288}
    with (
        patch.object(
            contradictions, "story_batches", return_value=nullcontext((0, iter([])))
        ),
        patch.object(dialogue, "connect") as connect,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = [
            answer(
                rows=[
                    {
                        "end": 1,
                        "fact": "Ира сообщила об изменении показаний.",
                        "clear": True,
                    }
                ]
            ),
            answer(
                rows=[
                    {
                        "n": 1,
                        "status": "covered",
                        "reason": "Уже описано",
                        "refs": [4],
                        "text": "",
                    }
                ]
            ),
        ]
        rows = contradictions.generate(
            Mock(),
            original,
            transcript,
            {"s1": source},
            {"audit": target} if external else {},
            Event(),
            Mock(),
        )
    raw = chat.call_args.args[0]["messages"][1]["content"]
    assert raw.count(phrase) == 1 and raw.count("Видно лицо") == 1
    data = json.loads(raw)
    assert data["speech"] == {"s1": source}
    assert data["observations"][0]["segmentIds"] == ["s1"]
    assert data["observations"][0]["allowed"] == [1, 2, 3, 4]
    for i, (sent, event) in enumerate(
        zip(data["events"], original["events"], strict=True), 1
    ):
        assert sent["n"] == i and sent["eventId"] == event["eventId"]
        assert sent["segmentIds"] == ["s1"] and sent["frames"] == event["frames"]
        assert (
            sent["roles"] == event["roles"] and sent["roles"]["speaker"][0]["confirmed"]
        )
    assert rows[0]["eventIds"] == ["e3"]

    # Даже одна запись не помещается: не обрезать кандидатов и не менять модель.
    original["events"][-1]["text"] = "длинное описание " * 800
    with (
        patch.object(
            contradictions, "story_batches", return_value=nullcontext((0, iter([])))
        ),
        patch.object(dialogue, "connect") as connect,
        pytest.raises(ContextOverflow),
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = answer(
            rows=[
                {
                    "end": 1,
                    "fact": "Ира сообщила об изменении показаний.",
                    "clear": True,
                }
            ]
        )
        contradictions.generate(
            Mock(),
            original,
            transcript,
            {"s1": source},
            {"audit": target} if external else {},
            Event(),
            Mock(),
        )
    assert chat.call_count == 1
