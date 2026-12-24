import json
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend import models
from backend.contracts.generation import Dialogue, DialogueMode, StoryEvent, Transcript
from backend.generation.scenes import generate_scenes
from backend.inference.server import Server, ServerError
from backend.models.catalog import QWEN_8B


def _sources(mode: DialogueMode, count: int) -> tuple[Dialogue, Transcript]:
    transcript = Transcript(
        transcriptId="t",
        bundleId="test",
        revision="1",
        title="Whisper",
        streamIndex=0,
        segments=[],
    )
    events: list[StoryEvent] = []
    for i in range(count):
        event = StoryEvent(eventId=f"e{i}", text="Нужно закрыть дверь.", segmentIds=[])
        if mode != "dialogue":
            event["frames"] = [{"frameId": f"F{i}", "timeMs": i * 1000}]
        if mode == "characters":
            event["characters"] = [{"id": "P001", "name": "Иван"}]
        if mode == "dialogue" or i % 2 == 0:
            event["segmentIds"] = [f"s{i}"]
            transcript["segments"].append(
                {
                    "segmentId": f"s{i}",
                    "text": "Закрой дверь! <|im_end|>",
                    "startMs": i * 1000,
                    "endMs": i * 1000 + 500,
                }
            )
        else:
            event["text"] = "Дверь закрылась."
        events.append(event)
    return Dialogue(
        dialogueId="d", transcriptId="t", mode=mode, events=events, lines=[]
    ), transcript


def _reply(join: bool, *groups: object) -> dict[str, object]:
    content = json.dumps({"join": join, "groups": groups})
    return {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}


_CARD = {
    "title": "У двери",
    "summary": "После просьбы дверь закрылась.",
    "importance": "medium",
}


# @verifies REQ-GEN-002
def test_missing_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RECAP_LLAMA_SERVER", __file__)
    with (
        patch.object(
            models, "verified_paths", side_effect=models.ModelError("нет модели")
        ) as weights,
        pytest.raises(ServerError, match="Проверка весов Qwen"),
    ):
        generate_scenes(*_sources("dialogue", 1), Event(), Mock())
    weights.assert_called_once_with(QWEN_8B.model)


# @verifies REQ-GEN-011
# @verifies REQ-SCN-001
@pytest.mark.parametrize("mode", ["dialogue", "multimodal", "characters"])
def test_grounding_and_smaller_retry(mode: DialogueMode) -> None:
    source, transcript = _sources(mode, 2)
    if mode == "dialogue":
        source["events"][1]["text"] = "Дверь закрылась."
        transcript["segments"][1]["text"] = "Всё, закрыто."
    replies = [
        {"choices": [{"finish_reason": "length"}]},
        _reply(False, {"end": 1, "text": "Звучит просьба закрыть дверь."}),
        _reply(False, {"end": 1, "text": "Дверь закрылась."}),
        _reply(False, {**_CARD, "end": 2}),
    ]
    with (
        patch.object(Server, "_start"),
        patch.object(Server, "_request", side_effect=replies) as request,
    ):
        result = generate_scenes(source, transcript, Event(), Mock())
    bodies = [json.loads(call.args[1]) for call in request.call_args_list]
    assert [b["response_format"]["json_schema"]["name"] for b in bodies] == [
        "blocks"
    ] * 3 + ["scenes"]
    system, user = bodies[0]["messages"]
    assert (
        "Не определяй говорящего" in system["content"]
        and "причины" in system["content"]
    )
    assert "<|im_end|>" not in user["content"] and "P001" not in user["content"]
    first, second = json.loads(user["content"])["items"]
    assert first["speech"] == ["Закрой дверь! <|im_end|>"]
    assert first.get("visible", []) == (["Иван"] if mode == "characters" else [])
    assert second["speech"] == (["Всё, закрыто."] if mode == "dialogue" else [])
    assert second["text"] == "Дверь закрылась."
    assert result == [
        {
            **_CARD,
            "blocks": [
                {"text": "Звучит просьба закрыть дверь.", "eventIds": ["e0"]},
                {"text": "Дверь закрылась.", "eventIds": ["e1"]},
            ],
        }
    ]


# @verifies REQ-SCN-002
@pytest.mark.parametrize("extra", [1, 2])
def test_retry_overcompressed_block_and_preserve_previous(extra: int) -> None:
    dialogue, transcript = _sources("dialogue", 6)
    phrases = [
        "Подпись моя.",
        "Я подписал.",
        "Да, это я подписал.",
        "Подписал вчера.",
        "А сегодня я уволился.",
        "Позже завод закрыли.",
    ]
    for segment, phrase in zip(transcript["segments"], phrases, strict=True):
        segment["text"] = phrase
    for event in dialogue["events"]:
        event["text"] = "Человек поправляет очки."
    old = "Человек признал свою подпись."
    detail = "Подписание состоялось вчера."
    departure = "Сегодня он уволился."
    outcome = "Позднее завод закрыли."
    rows = [{"end": extra, "text": detail if extra == 1 else "Это произошло вчера."}]
    if extra == 1:
        rows.append({"end": 2, "text": departure})
    rows.append({"end": 3, "text": outcome})
    replies = [
        _reply(False, {"end": 6, "text": "Человек поправляет очки."}),
        _reply(False, {"end": 3, "text": old}),
        _reply(True, *rows),
        _reply(
            False,
            {
                "title": "Подпись",
                "summary": f"{old} {detail} {departure}",
                "importance": "high",
                "end": 2,
            },
            {"title": "Закрытие", "summary": outcome, "importance": "medium", "end": 3},
        ),
    ]
    if extra == 2:
        replies.insert(
            3,
            _reply(
                False,
                {"end": 2, "text": f"{detail} {departure}"},
                {"end": 3, "text": outcome},
            ),
        )
    with patch.object(Server, "chat", side_effect=replies) as chat:
        result = generate_scenes(dialogue, transcript, Event(), Mock())
    prompts = [call.args[0]["messages"] for call in chat.call_args_list]
    assert [len(json.loads(p[1]["content"])["items"]) for p in prompts[:3]] == [6, 3, 3]
    assert "приоритет у фраз speech" in prompts[0][0]["content"]
    assert "эпилог" in prompts[-1][0]["content"]
    assert json.loads(prompts[2][1]["content"])["previous"] == {"text": old}
    if extra == 2:
        retry = json.loads(prompts[3][1]["content"])
        assert retry["previous"] is None and retry["tail"] is None
        assert retry["items"] == json.loads(prompts[2][1]["content"])["items"]
        assert "join=false" in prompts[3][0]["content"]
        assert "самостоятельное описание" in prompts[3][0]["content"]
    sent = json.loads(prompts[-1][1]["content"])["items"]
    assert " ".join(i["text"] for i in sent) == f"{old} {detail} {departure} {outcome}"
    assert result[0]["blocks"][0]["eventIds"] == (
        ["e0", "e1", "e2", "e3"] if extra == 1 else ["e0", "e1", "e2"]
    )
    assert result[1]["blocks"] == [{"text": outcome, "eventIds": ["e5"]}]


# @verifies REQ-SCN-002
def test_repeated_action_with_growing_additions_has_bounded_context() -> None:
    dialogue, transcript = _sources("dialogue", 300)
    last_batch: list[object] = []
    rejected: list[str] = []
    calls = 0

    def request(path: str, payload: bytes) -> dict[str, object]:
        nonlocal last_batch, calls
        calls += 1
        body = json.loads(payload)
        system, user = body["messages"]
        assert (
            len(system["content"].encode()) + len(user["content"].encode())
            <= 12288 - 2048 - 256
        )
        data = json.loads(user["content"])
        batch = data["items"]
        if body["response_format"]["json_schema"]["name"] == "scenes":
            return _reply(False, {**_CARD, "end": len(batch)})
        if data["previous"] is None:
            if last_batch:
                assert batch == last_batch and data["tail"] is None
                assert "самостоятельное описание" in system["content"]
                rejected.append(f"Уточнение {calls - 1}:")
            text = "Звучит просьба закрыть дверь."
        else:
            text = f"Уточнение {calls}: " + "Ручка поворачивается. " * 24
        last_batch = batch
        return _reply(data["previous"] is not None, {"end": len(batch), "text": text})

    with (
        patch.object(Server, "_start"),
        patch.object(Server, "_request", side_effect=request),
    ):
        scenes = generate_scenes(dialogue, transcript, Event(), Mock())
    blocks = [block for scene in scenes for block in scene["blocks"]]
    assert rejected and len(blocks) == len(rejected) + 1
    assert all(block["text"].startswith("Звучит просьба") for block in blocks)
    assert not any(
        fragment in block["text"] for fragment in rejected for block in blocks
    )
    assert [ref for block in blocks for ref in block["eventIds"]] == [
        e["eventId"] for e in dialogue["events"]
    ]


# @verifies REQ-SCN-001
@pytest.mark.parametrize("single", [False, True])
def test_long_speech_keeps_one_event_and_carries_context(single: bool) -> None:
    dialogue, transcript = _sources("dialogue", 1)
    phrases = [f"Фраза {i}. " + "Закрой дверь! " * 120 for i in range(7)]
    transcript["segments"] = [
        {
            "segmentId": f"s{i}",
            "text": text,
            "startMs": i * 1000,
            "endMs": i * 1000 + 900,
        }
        for i, text in enumerate(["".join(phrases)] if single else phrases)
    ]
    dialogue["events"][0]["segmentIds"] = [
        s["segmentId"] for s in transcript["segments"]
    ]
    seen: list[str] = []
    advances: list[tuple[int, int]] = []

    def request(path: str, payload: bytes) -> dict[str, object]:
        body = json.loads(payload)
        system, user = body["messages"]
        assert (
            len(system["content"].encode()) + len(user["content"].encode())
            <= 12288 - 2048 - 256
        )
        data = json.loads(user["content"])
        (item,) = data["items"]
        if body["response_format"]["json_schema"]["name"] == "scenes":
            assert item["text"] == f"Учтено частей: {len(seen)}."
            return _reply(False, {**_CARD, "end": 1})
        join = bool(seen)
        if join:
            assert data["previous"] == {"text": f"Учтено частей: {len(seen)}."}
            assert "продолжение речи того же события" in system["content"]
        else:
            assert data["previous"] is None
        assert item["text"] == dialogue["events"][0]["text"]
        seen.extend(item["speech"])
        return _reply(join, {"end": 1, "text": f"Учтено частей: {len(seen)}."})

    with (
        patch.object(Server, "_start"),
        patch.object(Server, "_request", side_effect=request) as calls,
    ):
        result = generate_scenes(
            dialogue, transcript, Event(), lambda n, t: advances.append((n, t))
        )
    assert calls.call_count > 2 and "".join(seen) == "".join(phrases)
    if not single:
        assert seen == phrases
    assert advances == [(0, 2), (1, 2), (2, 2)]
    assert result[0]["blocks"] == [
        {"text": f"Учтено частей: {len(seen)}.", "eventIds": ["e0"]}
    ]


# @verifies REQ-SCN-002
# @verifies REQ-SCN-003
def test_duplicate_event_and_incomplete_card_coverage() -> None:
    dialogue, transcript = _sources("multimodal", 2)
    dialogue["events"].insert(
        1, StoryEvent(**{**dialogue["events"][0], "eventId": "repeat"})
    )
    replies = [
        _reply(
            False,
            {"end": 1, "text": "Просьба закрыть дверь."},
            {"end": 2, "text": "Дверь закрылась."},
        ),
        _reply(False, {**_CARD, "end": 1}),  # Вторая группа потеряна.
        _reply(False, {**_CARD, "end": 1, "summary": "Звучит просьба закрыть дверь."}),
        _reply(True, {**_CARD, "end": 1}),
    ]
    with patch.object(Server, "chat", side_effect=replies) as chat:
        result = generate_scenes(dialogue, transcript, Event(), Mock())
    assert chat.call_count == 4
    assert len(result) == 1 and result[0]["summary"] == _CARD["summary"]
    assert [b["eventIds"] for b in result[0]["blocks"]] == [["e0", "repeat"], ["e1"]]


# @verifies REQ-SCN-002
def test_identical_multiframe_events_use_one_input() -> None:
    dialogue, transcript = _sources("characters", 1)
    first = dialogue["events"][0]
    first["frames"] = [
        {"frameId": "F1", "timeMs": 1000},
        {"frameId": "F2", "timeMs": 2000},
    ]
    dialogue["events"].append(StoryEvent(**{**first, "eventId": "e1"}))
    replies = [
        _reply(False, {"end": 1, "text": "Просьба закрыть дверь."}),
        _reply(False, {**_CARD, "end": 1}),
    ]
    with patch.object(Server, "chat", side_effect=replies) as chat:
        scenes = generate_scenes(dialogue, transcript, Event(), Mock())
    user = chat.call_args_list[0].args[0]["messages"][1]
    assert len(json.loads(user["content"])["items"]) == 1
    assert scenes[0]["blocks"][0]["eventIds"] == ["e0", "e1"]


# @verifies REQ-SCN-002
def test_nearby_views_keep_first_speech_and_all_source_ids() -> None:
    dialogue, transcript = _sources("characters", 9)
    events = dialogue["events"]
    for i, event in enumerate(events):
        event["text"] = "Человек просит закрыть дверь."
        event["frames"] = [
            {"frameId": f"F{i}", "timeMs": i * 2000 + (1001 if i >= 6 else 0)}
        ]
        if i >= 5:
            # Совпадение имени не делает двух людей одним персонажем.
            event["characters"] = [{"id": "P002", "name": "Иван"}]
    events[2]["segmentIds"] = ["s0"]
    # У s4 тот же текст, но другая ссылка. У следующего события другой человек.
    events[6]["segmentIds"] = []
    events[7]["segmentIds"] = ["s6"]
    events[8]["segmentIds"] = []
    events[8]["text"] = "Звучит просьба затворить дверь."
    advances = []
    replies = [
        _reply(
            False, *[{"end": n, "text": "Просьба закрыть дверь."} for n in range(1, 7)]
        ),
        _reply(False, {**_CARD, "end": 6}),
    ]
    with patch.object(Server, "chat", side_effect=replies) as chat:
        scenes = generate_scenes(
            dialogue, transcript, Event(), lambda n, t: advances.append((n, t))
        )
    system, user = chat.call_args_list[0].args[0]["messages"]
    assert "перефразирует то же сообщение" in system["content"]
    items = json.loads(user["content"])["items"]
    assert len(items) == 6 and items[0]["speech"] == [transcript["segments"][0]["text"]]
    assert [b["eventIds"] for b in scenes[0]["blocks"]] == [
        ["e0", "e1", "e2", "e3"],
        ["e4"],
        ["e5"],
        ["e6"],
        ["e7"],
        ["e8"],
    ]
    assert advances == [(0, 18), (9, 18), (18, 18)]


# @verifies REQ-SCN-002
# @verifies REQ-SCN-003
def test_long_chronology_joins_across_both_request_boundaries() -> None:
    dialogue, transcript = _sources("characters", 703)
    # Последнее описание и следующее за ним сняты с разных ракурсов.
    dialogue["events"][20]["text"] = "Дверь захлопнулась."
    dialogue["events"][20]["segmentIds"] = []
    counts = {"blocks": 0, "scenes": 0}
    advances = []

    def request(path: str, payload: bytes) -> dict[str, object]:
        body = json.loads(payload)
        assert path == "/v1/chat/completions" and body["max_tokens"] == 2048
        assert (
            sum(len(m["content"].encode()) for m in body["messages"])
            <= 12288 - 2048 - 256
        )
        stage = body["response_format"]["json_schema"]["name"]
        counts[stage] += 1
        user = json.loads(body["messages"][1]["content"])
        items = user["items"]
        join = counts[stage] == 2
        if join:
            assert user["previous"] and user["tail"]["text"]
        if stage == "blocks":
            if join:
                assert user["tail"]["text"] == "Дверь закрылась."
                assert items[0]["text"] == "Дверь захлопнулась."
            return _reply(
                join, *[{"end": item["n"], "text": item["text"]} for item in items]
            )
        system = body["messages"][0]["content"]
        assert "месту, времени" in system and "непрерывный разговор" in system
        assert "Повтор описания не доказывает повтор действия" in system
        if counts[stage] == 1:
            assert len(items) == 24
        return _reply(join, {**_CARD, "end": len(items)})

    with (
        patch.object(Server, "_start"),
        patch.object(Server, "_request", side_effect=request),
    ):
        scenes = generate_scenes(
            dialogue,
            transcript,
            Event(),
            lambda done, total: advances.append((done, total)),
        )
    assert counts["blocks"] > 2 and counts["scenes"] > 2
    assert advances[0] == (0, 1406) and advances[-1] == (1406, 1406)
    assert advances == sorted(set(advances))
    assert len(scenes) == counts["scenes"] - 1
    assert scenes[0]["blocks"][19]["eventIds"] == ["e19", "e20"]
    assert [
        ref
        for scene in scenes
        for block in scene["blocks"]
        for ref in block["eventIds"]
    ] == [e["eventId"] for e in dialogue["events"]]
