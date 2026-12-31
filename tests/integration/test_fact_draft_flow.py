import json
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.cache.files import Files, publish_new
from backend.generation.dialogue import Json
from backend.generation.fact_draft import generate_draft, validate_draft
from backend.inference.server import Cancelled, ServerError
from backend.ipc import insight_commands, recheck_commands
from backend.project import Draft, create_project
from tests.integration.test_fact_review_flow import _TARGET, _inputs, _reply

VERSION = "a" * 32
OTHER = "b" * 32
STAGES = ("blocks", "scenes", "threads", "plan", "recap")


def passage(data: Json, text: str) -> Json:
    if "supports" in data:
        return {"parts": [{"sourceId": data["supports"][0]["sourceId"], "text": text}]}
    return {"text": text}


def _answer(name: str, data: Json) -> Json:
    if name == "storySelection":
        return dict.fromkeys(data["slots"], "none")
    if name == "selectionCheck":
        return dict.fromkeys(data["pairs"], "none")
    if name == "blocks":
        count = len(data["items"])
        return {"ends": [*range(4, count, 4), count]}
    if name == "scenes":
        if "endField" in data["items"][0]:
            last = data["items"][-1]["n"]
            return {
                "join": False,
                "ends": {
                    item["endField"]: int(item["n"] == last) for item in data["items"]
                },
            }
        return {"join": False, "ends": [data["items"][-1]["n"]]}
    if name == "sceneText":
        return {"title": "Семья", "summary": "Разговор дома.", "importance": "high"}
    if name == "threads":
        if "selected" in data:
            mask = {f"s{s[0]}": 1 for s in data["scenes"]}
            return {
                "threads": [] if "after" in data else [{"sceneIds": mask}],
                "links": [],
            }
        return {"threads": [{"sceneIds": [s[0] for s in data["scenes"]]}], "links": []}
    if name == "bridges":
        return {"threads": [], "links": []}
    if name == "threadText":
        return {
            "threads": [
                {"title": "Семья", "text": "Семейный разговор."}
                for _ in data["threads"]
            ],
            "links": [{"text": "Продолжение встречи."} for _ in data["links"]],
        }
    if name == "boundaries":
        if "selected" in data:
            last = data["scenes"][-1][0]
            return {"ends": {f"s{s[0]}": int(s[0] == last) for s in data["scenes"]}}
        return {"ends": [data["scenes"][-1][0]]}
    text = data["facts"][0]["text"] if data["facts"] else "Стемнело."
    if "supports" in data and text.startswith("Он "):
        text = "Герой " + text[3:]
    return passage(data, text.rstrip(".") + ".")


def _request(body: Json) -> tuple[str, Json]:
    name = body["response_format"]["json_schema"]["name"]
    assert (
        sum(len(m["content"].encode()) for m in body["messages"])
        + len(json.dumps(body["response_format"]))
        <= 65536 - 8192
    )
    return name, json.loads(body["messages"][1]["content"])


# @verifies REQ-FACT-001
# @verifies REQ-GEN-011
def test_time_order_and_knowledge_survive_merging_and_unlinked_tail() -> None:
    story, speech, _, memory = _inputs(3)
    story["events"].pop()
    story["events"][0]["frames"] = [
        {"frameId": "f1", "timeMs": 100},
        {"frameId": "f2", "timeMs": 180},
    ]
    story["events"].insert(
        1,
        {
            "eventId": "e4",
            "text": "Вечер.",
            "segmentIds": [],
            "frames": [{"frameId": "f4", "timeMs": 150}],
        },
    )
    story["events"][0]["text"] = "Оля беременна."
    early, late, tail = memory["facts"]
    person = {"characterId": "p12", "basis": "direct", "segmentId": "s1"}
    early.update(
        id="fact1",
        kind="suspicion",
        text="Анна подозревала отцовство.",
        certainty="reported",
        participants={"speaker": person},
        knownBy=["Анна", "Лиза"],
        revealedMs=180,
        knowledge=[
            {"person": who, "sinceMs": at, "characterId": gid, "kind": "suspicion"}
            for who, at, gid in (("Анна", 180, "p12"), ("Лиза", 205, "p23"))
        ],
    )
    late.update(
        id="fact2", kind="knowledge", text="Отцовство подтверждено.", revealedMs=320
    )
    speech["segments"][1]["text"] = "Тест положительный."
    tail.update(
        id="fact3", eventIds=[], text="Прозвучал эпилог.", certainty="admission"
    )
    memory["facts"].reverse()
    original = deepcopy((story, speech, memory))
    calls: dict[str, list[int]] = {k: [] for k in ("blocks", "plan", "recap")}

    def chat(body: Json) -> Json:
        name, data = _request(body)
        raw = body["messages"][1]["content"]
        if "Оля беременна" in raw:
            assert (
                "visualNote" in raw
                and "только для видимых действий" in body["messages"][0]["content"]
            )
        answer = _answer(name, data)
        if name == "scenes":
            assert len(data["items"]) == 4
            return _reply(answer)
        if name == "sceneText":
            answer["title"] = "Отцовство подтверждено"
            return _reply(answer)
        if name == "threadText":
            answer["threads"][0]["text"] = "Отцовство подтверждено."
            return _reply(answer)
        if name == "threads":
            return _reply(answer)
        item = data["items"][0] if "items" in data else data
        at = item.get("timeMs", item.get("throughMs"))
        assert isinstance(at, int)
        calls[name].append(at)
        assert item["memoryId"] == VERSION
        if at < 320:
            assert all(
                v not in raw
                for v in (
                    "подтверждено",
                    "положительный",
                    "fact2",
                    "эпилог",
                )
            )
        if at <= 205:
            (fact,) = item["facts"]
            assert fact["kind"] == "suspicion"
            assert fact["participants"]["speaker"] == person
            assert fact["knownBy"] == (["Анна"] if at == 180 else ["Анна", "Лиза"])
            if at == 180:
                assert "Лиза" not in raw and "p23" not in raw
        if at == 180 and name == "plan":
            assert data["events"][1]["text"] == "Вечер."
            assert data["speech"][0]["text"] == "Фраза 1"
        if at == 205 and name in ("plan", "recap"):
            answer["text"] = "Лиза тоже заподозрила неладное."
        return _reply(answer)

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, _TARGET),
            Event(),
            Mock(),
            VERSION,
        )
    assert (story, speech, memory) == original
    assert all(times == [180, 205, 320, 380] for times in calls.values())
    assert result["scenes"][0]["blocks"][0]["eventIds"] == ["e1", "e4"]
    assert len(result["scenes"]) == 1
    assert result["scenes"][-1]["blocks"][-1]["eventIds"] == []
    assert result["scenes"][0]["factIds"] == ["fact1", "fact2", "fact3"]
    for stage in ("plan", "recap"):
        assert [r["factIds"] for r in result[stage]] == [
            ["fact1"],
            ["fact1"],
            ["fact2"],
            ["fact3"],
        ]
        assert all(r["memoryId"] == VERSION for r in result[stage])
    assert result["recap"][0]["text"] == early["text"]
    assert result["recap"][2]["text"] == late["text"]
    assert result["recap"][-1]["text"] == tail["text"]
    result["plan"][0]["memoryId"] = OTHER
    with pytest.raises(ValueError):
        validate_draft(result, VERSION, memory, story, speech, Event())


# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    "change",
    [
        {"memoryId": OTHER},
        {"segmentIds": ["s3"]},
        {"eventIds": ["e2"]},
        {"participants": {"speaker": {"segmentId": "s2", "basis": "direct"}}},
        {"id": "f2"},
    ],
)
def test_incompatible_source_stops_before_model(change: Json) -> None:
    story, speech, _, memory = _inputs()
    memory["facts"][0].update(change)
    with (
        patch("backend.generation.dialogue.connect") as connect,
        pytest.raises(ValueError),
    ):
        generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    connect.assert_not_called()


# @verifies REQ-FACT-008
@pytest.mark.parametrize("stage", (*STAGES, "sceneText", "threadText"))
@pytest.mark.parametrize("field", ["memoryId", "factIds", "text"])
def test_foreign_references_and_technical_text_are_not_published(
    stage: str, field: str
) -> None:
    story, speech, _, memory = _inputs()

    def chat(body: Json) -> Json:
        name, data = _request(body)
        answer = _answer(name, data)
        if name == stage:
            row = answer["threads"][0] if name in ("threads", "threadText") else answer
            key = "summary" if name == "sceneText" and field == "text" else field
            row[key] = {
                "memoryId": OTHER,
                "factIds": ["foreign"],
                "text": "Итог fact99.",
            }[field]
        return _reply(answer)

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        pytest.raises(ServerError),
    ):
        generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)


# @verifies REQ-FACT-008
# @verifies REQ-GEN-011
@pytest.mark.parametrize("stage", ["sceneText", "threadText", "plan", "recap"])
def test_prose_retry_hides_faces_but_keeps_same_evidence(stage: str) -> None:
    story, speech, _, memory = _inputs(6)
    speech["segments"][4]["text"] = "Макс, останься."
    memory["facts"][4].update(
        kind="suspicion",
        roles={"speaker": "", "addressee": "Макс"},
        participants={
            "speaker": {"characterId": "P004", "basis": "direct", "segmentId": "s5"},
            "addressee": {"characterId": "P009", "basis": "phrase", "segmentId": "s5"},
        },
    )
    memory["facts"][5].update(kind="knowledge", text="Позднее подтверждение.")
    original = deepcopy(memory)
    requests = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        reply = _answer(name, data)
        if name == "scenes":
            reply["ends"] = [2, 3]
        if name == "threads":
            reply["threads"] = [{"sceneIds": [1]}, {"sceneIds": [2]}]
        if name == stage and data["throughMs"] == 580:
            requests.append(data)
            raw = body["messages"][1]["content"]
            assert "Позднее подтверждение" not in raw and "Макс, останься." in raw
            row = reply["threads"][0] if stage == "threadText" else reply
            key = "summary" if stage == "sceneText" else "text"
            if len(requests) == 1:
                assert "P004" in raw
                row[key] = (
                    "Затем кто-то (по движению губ — персонаж P004) обратился к Максу."
                )
            else:
                assert "P004" not in raw and "P009" not in raw
                assert "без определения пола" in body["messages"][0]["content"]
                restored = deepcopy(data)
                roles = next(f for f in restored["facts"] if f["id"] == "f5")[
                    "participants"
                ]
                assert (
                    roles["speaker"]["characterId"] != roles["addressee"]["characterId"]
                )
                roles["speaker"]["characterId"] = "P004"
                roles["addressee"]["characterId"] = "P009"
                assert restored == requests[0]
                row[key] = "Макса попросили остаться."
        return _reply(reply)

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert len(requests) == 2 and memory == original
    assert result["facts"] == original["facts"]
    collection = {"sceneText": "scenes", "threadText": "threads"}.get(stage, stage)
    assert (
        result[collection][0]["summary" if stage == "sceneText" else "text"]
        == "Макса попросили остаться."
    )


# @verifies REQ-GEN-011
@pytest.mark.parametrize(
    "text",
    [
        "Полиция нашла подозреваемого благодаря системе распознавания лиц.",
        "Она освоила чтение по губам.",
        "Она сказала, что по движению губ узнала пароль.",
        "Анна объяснила, что по движению губ определила говорящего.",
        "Анна объяснила: «По движению губ я поняла, кто говорит».",
    ],
)
def test_story_about_recognition_is_not_a_technical_attribution(text: str) -> None:
    story, speech, _, memory = _inputs(1)
    speech["segments"][0]["text"] = text
    memory["facts"][0]["text"] = text
    written = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        row = _answer(name, data)
        if name in ("sceneText", "threadText", "plan", "recap"):
            assert data["facts"][0]["text"] == data["speech"][0]["text"] == text
            written.append(name)
            target = row["threads"][0] if name == "threadText" else row
            target["summary" if name == "sceneText" else "text"] = text
        return _reply(row)

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert written == ["sceneText", "threadText", "plan", "recap"]
    assert result["recap"][0]["text"] == text


# @verifies REQ-GEN-011
@pytest.mark.parametrize(
    "second",
    [
        "Женщина (P004) обращается к Максу.",
        "По движению губ обратились к Максу.",
        "Говорящий определён по результатам детекции.",
        "Кто-то (по движению губ — персонаж справа) обратился к Максу.",
        "Он сказал: «Это P004».",
        "Говорящий #1 обратился к Максу.",
        "Отмена",
    ],
)
def test_prose_retry_never_publishes_invalid_or_cancelled_text(second: str) -> None:
    story, speech, _, memory = _inputs()
    stop = Event()
    calls = 0

    def chat(body: Json) -> Json:
        nonlocal calls
        name, data = _request(body)
        row = _answer(name, data)
        if name == "sceneText":
            calls += 1
            row["summary"] = (
                "По движению губ персонаж P004 заговорил." if calls == 1 else second
            )
            if calls == 2 and second == "Отмена":
                stop.set()
        return _reply(row)

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        pytest.raises(Cancelled if second == "Отмена" else ServerError),
    ):
        generate_draft(story, speech, memory, {}, stop, Mock(), VERSION)
    assert calls == 2


# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    "fault", ["count", "foreign", "permanent", "cancel", "transport"]
)
def test_retry_thread_group_by_row_preserves_links(fault: str) -> None:
    story, speech, _, memory = _inputs()
    stop = Event()
    calls = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        row = _answer(name, data)
        if name in ("blocks", "scenes"):
            row["ends"] = [1, 2]
        if name == "threads":
            row["links"] = [{"fromScene": 1, "toScene": 2}]
        if name == "threadText":
            counts = (len(data["threads"]), len(data["links"]))
            calls.append(counts)
            if fault == "transport":
                raise ServerError("Нет соединения")
            if counts == (1, 1) or fault == "permanent":
                row["threads"] = []
                if fault == "cancel" and len(calls) == 2:
                    stop.set()
            elif fault == "foreign":
                row["threads"][0]["sceneIds"] = [999]
        return _reply(row)

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        if fault == "count":
            result = generate_draft(story, speech, memory, {}, stop, Mock(), VERSION)
            assert result["threads"][0]["factIds"] == ["f1", "f2"]
            assert result["links"] == [
                {"fromScene": 1, "toScene": 2, "text": "Продолжение встречи."}
            ]
            assert calls == [(1, 1), (1, 1), (1, 0), (0, 1)]
        else:
            with pytest.raises(Cancelled if fault == "cancel" else ServerError):
                generate_draft(story, speech, memory, {}, stop, Mock(), VERSION)
            assert (
                len(calls)
                == {"cancel": 2, "transport": 1, "foreign": 4, "permanent": 4}[fault]
            )


# @verifies REQ-FACT-008
@pytest.mark.parametrize("fault", ["duplicate", "foreign", "permanent", "cancel"])
def test_duplicate_block_ends_require_new_valid_ranges(fault: str) -> None:
    story, speech, _, memory = _inputs(5)
    stop = Event()
    calls = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        row = _answer(name, data)
        if name == "blocks":
            size = len(data["items"])
            calls.append(size)
            assert [r["n"] for r in data["items"]] == list(range(1, size + 1))
            if size == 5:
                row["ends"] = [2, 3, 4, 5, 5]
                if len(calls) == 2:
                    assert "Без повторов" in body["messages"][0]["content"]
                    if fault == "cancel":
                        stop.set()
            elif fault == "foreign":
                row["ends"] = [999, size]
            elif fault == "permanent":
                row["ends"] = [size, size]
        return _reply(row)

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        if fault == "duplicate":
            result = generate_draft(story, speech, memory, {}, stop, Mock(), VERSION)
            assert calls == [5, 5, 2, 3]
            blocks = result["scenes"][0]["blocks"]
            assert [b["eventIds"] for b in blocks] == [["e1", "e2"], ["e3", "e4", "e5"]]
            assert [b["factIds"] for b in blocks] == [["f1", "f2"], ["f3", "f4", "f5"]]
            assert result["recap"][0]["factIds"] == [f"f{i}" for i in range(1, 6)]
        else:
            with pytest.raises(Cancelled if fault == "cancel" else ServerError):
                generate_draft(story, speech, memory, {}, stop, Mock(), VERSION)
            assert (
                calls
                == {
                    "cancel": [5, 5],
                    "foreign": [5, 5, 2, 2],
                    "permanent": [5, 5, 2, 2, 1, 1],
                }[fault]
            )


# @verifies REQ-FACT-008
@pytest.mark.parametrize("stage", ["threads", "links", "boundaries"])
def test_model_cannot_select_nonexistent_scene_or_skip_the_tail(stage: str) -> None:
    story, speech, _, memory = _inputs()

    def chat(body: Json) -> Json:
        name, data = _request(body)
        answer = _answer(name, data)
        if name in ("blocks", "scenes"):
            answer["ends"] = [1, 2]
        if name == "threads":
            if stage == "threads":
                answer["threads"][0]["sceneIds"] = [1, 3]
            if stage == "links":
                answer["links"] = [{"fromScene": 999, "toScene": 1}]
        if name == "boundaries":
            answer["ends"] = [1]
        return _reply(answer)

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        pytest.raises(ServerError),
    ):
        generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)


# @verifies REQ-FACT-008
# @verifies REQ-GEN-011
@pytest.mark.parametrize("stage", ["plan", "recap"])
@pytest.mark.parametrize(
    "fault",
    [
        "length",
        "extra",
        "repeat",
        "oversize",
        "unfinished",
        "foreign",
        "id",
        "invalid_json",
    ],
)
def test_short_passage_after_long_appendix_keeps_sources(
    stage: str, fault: str
) -> None:
    story, speech, _, memory = _inputs(6)
    for f in memory["facts"][:5]:
        f["kind"] = "suspicion"
        f["text"] += "."
    memory["facts"][4]["text"] = "Анна лишь подозревала обман."
    last = memory["facts"][5]
    last.update(
        kind="knowledge",
        text="Иван признался в обмане.",
        roles={"speaker": "Иван", "addressee": "Анна"},
        participants={
            "speaker": {"characterId": "P004", "basis": "direct", "segmentId": "s6"}
        },
    )
    speech["segments"][5]["text"] = "Да, я солгал."
    original = deepcopy(memory)
    previous = memory["facts"][4]["text"]
    appendix = (
        "\n\nПлан: "
        + "Перечень движений. " * 670
        + "\n\nThreads: история\nLinks: продолжение"
    )
    requests = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        row = _answer(name, data)
        if name not in ("plan", "recap"):
            return _reply(row)
        system, raw = [m["content"] for m in body["messages"]]
        assert system.endswith("без приложений.") and '{"text":' in system
        assert "Threads:" not in raw and "Перечень движений" not in raw
        if data["throughMs"] == 580:
            assert "признался" not in raw and "солгал" not in raw
            return _reply({"text": previous + appendix})
        if name != stage or data["throughMs"] != 680:
            return _reply(row)
        requests.append(data)
        assert data["facts"] == [last] and data["speech"] == [speech["segments"][5]]
        if len(requests) > 1:
            assert data == {**requests[0], "previous": None}
            return _reply(row)
        assert data["previous"] == previous
        bad = "Неверный ответ."
        if fault == "length":
            reply = _reply({"text": bad + appendix})
            reply["choices"][0]["finish_reason"] = "length"
            return reply
        if fault == "invalid_json":
            reply = _reply({"text": bad + appendix})
            reply["choices"][0]["message"]["content"] += '{"text":"Чужой ответ."}'
            return reply
        if fault == "extra":
            return _reply({"text": bad, "links": []})
        return _reply(
            {
                "text": {
                    "repeat": previous,
                    "oversize": "Слишком много деталей, " * 1200 + "конец.",
                    "unfinished": "Незаконченная мысль" + appendix,
                    "foreign": bad + appendix + " " + OTHER,
                    "id": bad + appendix + " fact999",
                }[fault]
            }
        )

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert len(requests) == 2
    for key in ("plan", "recap"):
        assert [p["text"] for p in result[key]] == [f["text"] for f in memory["facts"]]
        assert result[key][-1]["factIds"] == ["f6"]
    assert result["facts"] == original["facts"]


# @verifies REQ-FACT-008
@pytest.mark.parametrize("stage", ["plan", "recap"])
@pytest.mark.parametrize(
    "fault",
    ["length", "multiline", "sentences", "header", "literal", "permanent", "cancel"],
)
def test_passage_retries_bounded_without_truncating_stage(
    stage: str, fault: str
) -> None:
    story, speech, _, memory = _inputs(1)
    stop = Event()
    calls = 0

    def chat(body: Json) -> Json:
        nonlocal calls
        name, data = _request(body)
        if name != stage:
            return _reply(_answer(name, data))
        calls += 1
        if fault == "cancel" and calls == 2:
            stop.set()
        if fault == "length" and calls == 3:
            return _reply({"text": "У неё был план: найти письмо."})
        text = {
            "multiline": "Анна ушла.\n\nИван остался.",
            "sentences": "Анна ушла. Иван остался."
            + (" Макс ответил." if stage == "recap" else ""),
            "header": "План: Анна ушла.",
            "literal": r"Анна ушла.\n\nПлан: уход.\n\nThreads: уход.",
        }.get(fault, "Анна ушла.")
        reply = _reply({"text": text})
        if fault in ("length", "permanent", "cancel"):
            reply["choices"][0]["finish_reason"] = "length"
        return reply

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        if fault == "length":
            result = generate_draft(story, speech, memory, {}, stop, Mock(), VERSION)
            assert result[stage][0]["text"] == "У неё был план: найти письмо."
        else:
            with pytest.raises(Cancelled if fault == "cancel" else ServerError):
                generate_draft(story, speech, memory, {}, stop, Mock(), VERSION)
    assert calls == (2 if fault == "cancel" else 3)


# @verifies REQ-FACT-008
@pytest.mark.parametrize(
    ("stage", "fault"),
    [
        ("recap", "overlap"),
        ("plan", "unfinished"),
        ("recap", "unfinished"),
        ("plan", "limit"),
        ("recap", "limit"),
    ],
)
def test_passage_rewrites_overlap_or_unfinished_stop(stage: str, fault: str) -> None:
    story, speech, _, memory = _inputs()
    previous = "Анна нашла письмо. Она заподозрила обман."
    memory["facts"][0].update(kind="suspicion", text="Анна заподозрила обман.")
    memory["facts"][1].update(kind="knowledge", text="Иван признался.")
    requests = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        if name != stage:
            return _reply(_answer(name, data))
        if data["throughMs"] == 180:
            return (
                _reply({"text": previous})
                if stage == "recap"
                else _reply(_answer(name, data))
            )
        requests.append(data)
        assert "Закончи предложение точкой" in body["messages"][0]["content"]
        if len(requests) > 1:
            assert data == {**requests[0], "previous": None}
            return _reply({"text": "Иван признался."})
        if fault == "overlap":
            assert data["previous"] == previous
            return _reply({"text": "Она заподозрила обман. Иван признался."})
        text = "Анна узнала, что"
        if fault == "limit":
            schema = body["response_format"]["json_schema"]["schema"]
            maximum = schema["properties"]["text"]["maxLength"]
            text = "Анна узнала, что " + ("письмо осталось в доме " * 12)
            text = text[:maximum]
        return _reply({"text": text})

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert len(requests) == 2
    assert result[stage][-1]["text"] == "Иван признался."


# @verifies REQ-FACT-008
def test_long_map_reduces_history_but_keeps_originals() -> None:
    story, speech, _, memory = _inputs(333)
    for i, f in enumerate(memory["facts"], 1):
        f.update(
            id=f"fact{i}",
            kind="suspicion" if i == 201 else "uncertain",
            knownBy=[],
            text="Важное сообщение. " * 52,
        )
        if i in (227, 229):
            f["text"] = "Позже выясняется отцовство."
    assert len(json.dumps(memory, ensure_ascii=False).encode()) > 660000

    calls: list[str] = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        calls.append(name)
        if name == "recap" and "fact333" in data["factIds"]:
            assert data["facts"][-1] == memory["facts"][-1]
        if name in ("plan", "recap") and "fact201" in data["factIds"]:
            assert data["throughMs"] == 20180
            assert "отцовство" not in body["messages"][1]["content"]
        if name == "threads":
            assert "fact201" in [f["id"] for f in data["facts"]]
        answer = _answer(name, data)
        if name in ("plan", "recap"):
            answer["text"] = f"Продолжение истории в момент {data['throughMs']}."
        return _reply(answer)

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        result = generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, _TARGET),
            Event(),
            Mock(),
            VERSION,
        )
    assert result["facts"] == memory["facts"]
    assert result["recap"][-1]["factIds"][-1] == "fact333"
    assert "bridges" not in calls
    assert len(calls) < 120
    assert len(result["scenes"]) < 10


# @verifies REQ-FACT-008
# @verifies REQ-GEN-015
def test_saved_draft_only_for_selected_memory_and_last_paragraph_cancellation(
    tmp_path: Path,
) -> None:
    story, speech, _, memory = _inputs()
    memory["facts"][0]["kind"] = "suspicion"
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
    choice.insight = insight_commands.request(
        {"kind": "draft", "memoryId": VERSION}, "generateInsight"
    )
    files = Files(choice.project)
    for identity in (VERSION, OTHER):
        source = deepcopy(memory)
        if identity == OTHER:
            source["facts"][0]["text"] = "Другая память."
        files.put(
            insight_commands.prefix(choice, False) + identity,
            json.dumps(
                {"summary": {"kind": "facts", "insightId": identity}, "answer": source}
            ).encode(),
        )
    stop = Event()
    cancel = False

    def chat(body: Json) -> Json:
        name, data = _request(body)
        if cancel and name == "recap" and data["blockIds"] == [2]:
            stop.set()
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        saved = recheck_commands.run(choice, "one", stop, Mock(), publish_new)
        assert saved["event"] == "insightReady"
        original = {p: p.read_bytes() for p in files.root.iterdir()}
        cancel = True
        cancelled = recheck_commands.run(choice, "two", stop, Mock(), publish_new)
    assert cancelled["event"] == "stopped"
    assert original == {p: p.read_bytes() for p in files.root.iterdir()}
    reopened = next(insight_commands.records(choice, saved["insightId"]))
    assert reopened["summary"]["memoryId"] == VERSION
    assert reopened["answer"]["facts"] == memory["facts"]
    assert reopened["answer"]["recap"][0]["text"] == "Свидетельство 1."
    key = insight_commands.prefix(choice, False) + saved["insightId"]
    for field in ("links", "eventIds", "throughMs", "factIds", "blockIds"):
        changed = deepcopy(reopened)
        answer = changed["answer"]
        block = answer["scenes"][0]["blocks"][0]
        if field == "links":
            answer["links"] = [{"fromScene": 999, "toScene": 1, "text": "Причина."}]
        elif field == "blockIds":
            answer["recap"][0]["blockIds"] = [2]
        elif field == "throughMs":
            for row in (block, answer["plan"][0], answer["recap"][0]):
                row[field] += 1
        else:
            block[field] = ["e2" if field == "eventIds" else "f2"]
        files.put(key, json.dumps(changed).encode())
        with pytest.raises(ValueError):
            next(insight_commands.records(choice, saved["insightId"]))


# @verifies REQ-FACT-008
# @verifies REQ-GEN-011
def test_shared_phrase_embargo_and_overlapping_event_prefix() -> None:
    story, speech, _, memory = _inputs(4)
    story["events"][0]["frames"] = [
        {"frameId": "f1", "timeMs": 100},
        {"frameId": "f2", "timeMs": 500},
    ]
    story["events"][0]["text"] = "Максим сообщил Оле, что она беременна."
    story["events"].insert(
        1,
        {
            "eventId": "e5",
            "text": "Темнеет.",
            "segmentIds": [],
            "frames": [{"frameId": "f3", "timeMs": 300}],
        },
    )
    early, late, shared, ordinary = memory["facts"]
    early.update(kind="suspicion", text="Лишь подозрение.")
    late.update(revealedMs=400, text="Секрет раскрыт.")
    shared.update(
        startMs=200,
        segmentIds=["s2", "s3"],
        eventIds=["e2", "e3"],
        text="Секрет в двух фразах.",
    )
    ordinary.update(
        startMs=300, endMs=380, segmentIds=["s3"], eventIds=["e3"], text="Разговор."
    )
    speech["segments"][1]["text"] = "Секрет отцовства."
    seen = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        raw = body["messages"][1]["content"]
        if "беременна" in raw:
            assert (
                "visualNote" in raw
                and "только для видимых действий" in body["messages"][0]["content"]
            )
        if name in ("plan", "recap"):
            if name == "recap":
                seen.append(data["throughMs"])
            if data["throughMs"] < 400:
                assert "Секрет" not in raw and "s2" not in raw
            else:
                assert "Секрет отцовства." in raw
        if name == "blocks":
            for item in data["items"]:
                if item["timeMs"] < 400:
                    assert "Секрет" not in json.dumps(item, ensure_ascii=False)
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        answer = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert seen == [180, 380, 500]
    blocks = [b for scene in answer["scenes"] for b in scene["blocks"]]
    assert [i for b in blocks for i in b["eventIds"]] == ["e1", "e5", "e2", "e3", "e4"]
    assert all(b["throughMs"] == 500 for b in blocks if b["eventIds"])
    assert answer["recap"][1]["factIds"] == ["f4"]


# @verifies REQ-FACT-008
def test_shared_scene_threads_links_and_merged_plan_without_future_text() -> None:
    story, speech, _, memory = _inputs(3)
    for f in memory["facts"]:
        f.update(kind="uncertain", knownBy=[])
    memory["facts"][-1]["text"] = "Финальная тайна."

    def chat(body: Json) -> Json:
        name, data = _request(body)
        if name in ("blocks", "scenes"):
            return _reply({**_answer(name, data), "ends": [1, 2, 3]})
        if name == "threads":
            return _reply(
                {
                    "threads": [
                        {"sceneIds": [1, 2]},
                        {"sceneIds": [2, 3]},
                    ],
                    "links": [
                        {"fromScene": 1, "toScene": 2},
                        {"fromScene": 2, "toScene": 3},
                    ],
                }
            )
        if name == "boundaries":
            assert data["links"][0][:2] == [1, 2]
            return _reply({"ends": [2, 3]})
        if name in ("sceneText", "threadText"):
            result = _answer(name, data)
            if data["throughMs"] <= 280:
                assert "Финал" not in body["messages"][1]["content"]
                assert "Фраза 3" not in body["messages"][1]["content"]
            elif name == "threadText":
                result["links"][0]["text"] = "Финальная связь."
            return _reply(result)
        if data["throughMs"] == 280:
            assert "Финал" not in body["messages"][1]["content"]
            assert "Фраза 3" not in body["messages"][1]["content"]
            if name == "plan":
                assert data["threads"] == [{"sceneIds": [1, 2]}, {"sceneIds": [2]}]
                assert data["links"] == [{"fromScene": 1, "toScene": 2}]
        else:
            assert data["previous"] == "Свидетельство 1."
            if name == "plan":
                assert data["links"][0]["text"] == "Финальная связь."
        return _reply(_answer(name, data))

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        answer = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert [t["factIds"] for t in answer["threads"]] == [["f1", "f2"], ["f2", "f3"]]
    for stage in ("plan", "recap"):
        assert [p["sceneIds"] for p in answer[stage]] == [[1, 2], [3]]
        assert [p["blockIds"] for p in answer[stage]] == [[1, 2], [3]]


# @verifies REQ-FACT-008
# @verifies REQ-GEN-011
def test_early_scene_and_thread_keep_action_without_late_answer() -> None:
    story, speech, _, memory = _inputs()
    visual = "Анна сожгла письмо."
    story["events"][0]["text"] = visual
    story["events"][0]["frames"] = [{"frameId": "f9", "timeMs": 120}]
    speech["segments"][0]["text"] = "Теперь всё."
    speech["segments"][1]["text"] = "Тест положительный."
    early, late = memory["facts"]
    early.update(
        kind="suspicion",
        text="Анна только подозревала.",
        participants={
            "speaker": {"basis": "direct", "characterId": "p12", "segmentId": "s1"}
        },
    )
    late.update(kind="knowledge", text="Отцовство подтверждено.")
    seen = set()

    def chat(body: Json) -> Json:
        name, data = _request(body)
        raw = body["messages"][1]["content"]
        row = _answer(name, data)
        if name == "scenes":
            assert "Тест положительный" in raw
            row["ends"] = [1, 2]
        if name == "threads":
            assert "Отцовство подтверждено" in raw
            row["threads"] = [{"sceneIds": [1]}, {"sceneIds": [1, 2]}]
        if name == "boundaries":
            row["ends"] = [2]
        if name == "blocks":
            if data["items"][0]["timeMs"] != 180:
                return _reply(row)
        elif (
            name not in ("scenes", "threads", "boundaries") and data["throughMs"] != 180
        ):
            if name == "sceneText":
                row["title"] = late["text"]
            return _reply(row)
        if name not in ("scenes", "threads", "boundaries"):
            assert all(
                t not in raw for t in ("положительный", "подтверждено", "s2", "f2")
            )
        assert visual in raw and "visualNote" in raw and "Теперь всё." in raw
        assert "только для видимых действий" in body["messages"][0]["content"]
        assert "direct" in raw
        seen.add(name)
        if name == "sceneText":
            row["summary"] = visual
        elif name == "threadText":
            assert data["threads"] == [{"sceneIds": [1]}]
            row["threads"][0]["text"] = visual
        elif name in ("plan", "recap"):
            row["text"] = visual
        return _reply(row)

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        answer = generate_draft(story, speech, memory, {}, Event(), Mock(), VERSION)
    assert seen == {*STAGES, "boundaries", "sceneText", "threadText"}
    assert len(answer["scenes"]) == 2
    assert answer["scenes"][0]["summary"] == visual
    assert answer["scenes"][0]["blocks"][0]["text"] == early["text"]
    assert answer["scenes"][1]["title"] == late["text"]
    assert all(answer[k][0]["text"] == visual for k in ("threads", "plan", "recap"))


# @verifies REQ-FACT-008
# @verifies REQ-GEN-011
@pytest.mark.parametrize("merge", [False, True])
def test_small_budget_with_two_hundred_scenes_or_one_long_scene(merge: bool) -> None:
    story, speech, _, memory = _inputs(200)
    for i, f in enumerate(memory["facts"], 1):
        f.update(
            id=f"fact{i}",
            text="Обсуждали обстоятельства произошедшего. " * 19,
            kind="uncertain",
        )
    memory["facts"][4].update(kind="suspicion", text="Анна только подозревала.")
    memory["facts"][79].update(kind="knowledge", text="Отцовство подтверждено.")
    target = _TARGET.copy()
    target["context"] = 12288
    seen: dict[str, list[int]] = {"threads": [], "boundaries": [], "threadText": []}
    partial = []
    bridge_requests: list[list[int]] = []

    def chat(body: Json) -> Json:
        name, data = _request(body)
        assert (
            sum(len(m["content"].encode()) for m in body["messages"])
            + len(json.dumps(body["response_format"]))
            <= 12288 - 2048
        )
        row = _answer(name, data)
        if name == "bridges":
            catalog = {s[0]: s for s in data["scenes"]}
            bridge_requests.append(list(catalog))
            if 5 in catalog and 80 in catalog:
                assert catalog[80][1] > catalog[5][1] + 1
                assert "Догадка" in catalog[5][2] and "Разгадка" in catalog[80][2]
                return _reply(
                    {
                        "threads": [{"sceneIds": [5, 80]}, {"sceneIds": list(catalog)}],
                        "links": [{"fromScene": 5, "toScene": 80}],
                    }
                )
        if (
            name in ("plan", "recap", "sceneText", "threadText")
            and data["throughMs"] < 8080
        ):
            assert "подтверждено" not in body["messages"][1]["content"]
            assert "Разгадка" not in body["messages"][1]["content"]
        if name == "blocks" or (name == "scenes" and not merge):
            row["ends"] = [r["n"] for r in data["items"]]
        if name == "scenes" and merge:
            row["join"] = data["previous"] is not None
        if name == "sceneText":
            if "parts" in data:
                partial.append(data["parts"][-1]["blockRange"][1])
            row.update(
                title="Семейная история возвращения. " * 6,
                summary="В разговоре вспомнили историю письма. " * 14,
            )
            if not merge and data["throughMs"] in (580, 8080):
                row["title"] = "Догадка" if data["throughMs"] == 580 else "Разгадка"
        if name in seen:
            ids = [r[0] for r in data["scenes"]]
            seen[name].extend(ids)
            if name == "threads" and len(ids) > 1:
                row["links"] = [{"fromScene": ids[0], "toScene": ids[-1]}]
            if name == "threadText" and row["threads"]:
                row["threads"][0]["text"] = "История семьи. " * 30
                if {"sceneIds": [5, 80]} in data["threads"]:
                    assert data["throughMs"] == 8080 and 5 in ids and max(ids) == 80
                    assert "Отцовство подтверждено" in body["messages"][1]["content"]
                    row["threads"][-1]["text"] = "Позднее отцовство подтверждено."
                    row["links"][-1]["text"] = "Догадка получила подтверждение."
        if name == "plan" and not merge and 80 in data["sceneIds"]:
            assert {"fromScene": 5, "toScene": 80} in data["links"]
            assert {"sceneIds": [5, 80]} in data["threads"]
        if name in ("plan", "recap"):
            row["text"] = f"Вспомнили эпизод {data['blockIds'][0]}."
        return _reply(row)

    with patch(
        "backend.generation.dialogue.connect", return_value=nullcontext(Mock(chat=chat))
    ):
        answer = generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, target),
            Event(),
            Mock(),
            VERSION,
        )
    assert len(answer["scenes"]) == (1 if merge else 200)
    if merge:
        assert partial[-1] == 200 and not seen["boundaries"] and not bridge_requests
    else:
        assert seen["boundaries"] == list(range(1, 201))
        assert set(seen["threads"]) == set(seen["threadText"]) == set(range(1, 201))
        assert max(l["toScene"] for l in answer["links"]) == 200
        (line,) = [t for t in answer["threads"] if t["sceneIds"] == [5, 80]]
        (wide,) = [ids for ids in bridge_requests if 5 in ids and 80 in ids]
        assert any(
            t["sceneIds"] == wide and t["factIds"] == [f"fact{i}" for i in wide]
            for t in answer["threads"]
        )
        assert line["factIds"] == ["fact5", "fact80"] and line["throughMs"] == 8080
        assert line["text"] == "Позднее отцовство подтверждено."
        assert {
            "fromScene": 5,
            "toScene": 80,
            "text": "Догадка получила подтверждение.",
        } in answer["links"]
    assert any("fact200" in t["factIds"] for t in answer["threads"])
    assert [k for p in answer["recap"] for k in p["factIds"]] == [
        f["id"] for f in memory["facts"]
    ]
    assert answer["facts"] == memory["facts"]


# @verifies REQ-FACT-008
@pytest.mark.parametrize("wrong", ["gap", "same", "reverse", "version"])
def test_bridge_rejects_references_outside_requested_pages(wrong: str) -> None:
    story, speech, _, memory = _inputs(96)
    target = _TARGET.copy()
    target["context"] = 12288

    def chat(body: Json) -> Json:
        name, data = _request(body)
        row = _answer(name, data)
        if name in ("blocks", "scenes"):
            row["ends"] = [r["n"] for r in data["items"]]
        if name == "bridges":
            visible = {s[0] for s in data["scenes"]}
            if 5 in visible and 80 in visible:
                assert 40 not in visible
                if wrong == "gap":
                    row["threads"] = [{"sceneIds": [5, 40, 80]}]
                elif wrong == "same":
                    row["links"] = [{"fromScene": 1, "toScene": 2}]
                elif wrong == "reverse":
                    row["links"] = [{"fromScene": 80, "toScene": 5}]
                else:
                    row["threads"] = [{"sceneIds": [5, 80], "memoryId": OTHER}]
        return _reply(row)

    with (
        patch(
            "backend.generation.dialogue.connect",
            return_value=nullcontext(Mock(chat=chat)),
        ),
        pytest.raises(ServerError, match="bridges"),
    ):
        generate_draft(
            story,
            speech,
            memory,
            dict.fromkeys(STAGES, target),
            Event(),
            Mock(),
            VERSION,
        )
