import json
from threading import Event
from unittest.mock import Mock, patch

import pytest

from backend.contracts.generation import SpeechSource
from backend.generation import event_roles, role_context
from backend.generation.dialogue import Json, _Budget
from backend.generation.narrative import _overview, _request, generate_narrative
from backend.generation.scenes import Scene, _group, _sources, generate_scenes
from backend.inference.server import ContextOverflow, Server
from backend.ipc.scene_commands import Analysis, _edit_fields
from tests.integration.test_dialogue_flow import answer
from tests.integration.test_facts_flow import _sources as phrases
from tests.integration.test_narrative_flow import _TARGET
from tests.integration.test_scenes_flow import _CARD
from tests.unit.test_event_roles import FACES


# @verifies REQ-CAST-012
# @verifies REQ-PLT-006
def test_distinct_roles_and_silent_actor() -> None:
    story, transcript = phrases(3)
    story["mode"] = "characters"
    event = story["events"][0]
    assert role_context.sources(story, transcript) == {}
    first, second, third = transcript["segments"]
    event["segmentIds"] = ["s0", "s1", "s2"]
    event["speakers"] = [
        SpeechSource(
            **first,
            basis="profile",
            faceId="P002",
            name="Лев",
            reason="Профиль",
            frameIds=[],
        ),
        SpeechSource(
            **second,
            basis="unknown",
            faceId="",
            name="",
            reason="Нет данных",
            frameIds=[],
        ),
        SpeechSource(
            **third,
            basis="narrator",
            faceId="",
            name="",
            reason="За кадром",
            frameIds=[],
        ),
    ]
    event["roles"] = event_roles.resolve(
        event,
        [event_roles.Hint("addressee", "s0", "Ира")],
        {s["segmentId"]: s for s in transcript["segments"]},
        FACES,
        event_roles.names(FACES),
    )
    for i, face in enumerate(("P001", "P002"), 2):
        story["events"].append(
            {
                "eventId": f"e{i}",
                "segmentIds": [],
                "text": "Открывает дверь.",
                "frames": [{"frameId": "f5", "timeMs": 200}],
            }
        )
        silent = story["events"][-1]
        silent["roles"] = event_roles.resolve(
            silent,
            [event_roles.Hint("actor", "f5", face)],
            {},
            FACES,
            event_roles.names(FACES),
        )
    _, ends = _sources(story, transcript, Event())
    assert ends == [0, 1, 2, 3]
    sources = role_context.sources(story, transcript)
    a, b, c, _ = sources["e1"]
    assert a["addressee"] == [["phrase", False, "P001", "Ира", "Ира"]]
    assert a["speaker"] == [["profile", False, "P002", "Лев", ""]]
    assert b["speaker"] == [["unknown", False, "", "", ""]]
    assert c["speaker"] == [["narrator", False, "", "", ""]]
    assert "addressee" not in b and "actor" not in a
    assert sources["e2"][0]["actor"] == [["frame", False, "P001", "Ира", ""]]
    assert sources["e3"][0]["actor"] == [["frame", False, "P002", "Лев", ""]]
    assert sources["e2"][0]["action"] == "Открывает дверь."
    assert sources["e2"][0]["sourceId"] == "f5"


# @verifies REQ-PLT-006
# @verifies REQ-SCN-002
def test_split_speech_keeps_sources_separate_and_retries_labels() -> None:
    story, transcript = phrases(40)
    story["mode"] = "characters"
    event = story["events"][0]
    for s in transcript["segments"]:
        s["text"] = s["segmentId"] + " Важная фраза." * 12
    event["segmentIds"] = [s["segmentId"] for s in transcript["segments"]]
    event["roles"] = event_roles.speech_roles(event)
    seen: list[str] = []

    def chat(body: Json) -> Json:
        system, user = [m["content"] for m in body["messages"]]
        assert len((system + user).encode()) + 256 <= 10240
        data = json.loads(user)
        if body["response_format"]["json_schema"]["name"] == "scenes":
            assert data["evidence"][0]["item"] == 1
            return answer(join=False, groups=[dict(_CARD, end=1)])
        if not seen and "Исправь формат" not in system:
            return answer(join=False, groups=[{"end": 1, "text": "Метка speaker"}])
        if data.get("evidence"):
            assert all(
                r["item"] == 0 and r["sourceId"] in seen for r in data["evidence"]
            )
        for row in data["items"][0]["speech"]:
            assert row["speech"] == transcript["segments"][len(seen)]["text"]
            assert row["speaker"] == [["unknown", False, "", "", ""]]
            seen.append(row["sourceId"])
        return answer(join=bool(data["previous"]), groups=[{"end": 1, "text": "Факт."}])

    with patch.object(Server, "chat", side_effect=chat) as calls:
        generate_scenes(story, transcript, Event(), Mock())
    assert calls.call_count > 3 and seen == event["segmentIds"]


# @verifies REQ-PLT-006
def test_oversize_quote_is_not_truncated_or_assigned_to_next_speaker() -> None:
    story, transcript = phrases(2)
    story["mode"] = "characters"
    first, second = transcript["segments"]
    first["text"] = "Слишком длинная фраза." * 1000
    event = story["events"][0]
    event["segmentIds"] = ["s0", "s1"]
    event["roles"] = event_roles.speech_roles(event)
    replies = [
        answer(join=False, groups=[{"end": 1, "text": "Начало."}]),
        answer(join=True, groups=[{"end": 1, "text": "Завершение."}]),
        answer(join=False, groups=[dict(_CARD, end=1)]),
    ]
    with patch.object(Server, "chat", side_effect=replies) as chat:
        generate_scenes(story, transcript, Event(), Mock())
    start, end, card = [
        json.loads(c.args[0]["messages"][1]["content"]) for c in chat.call_args_list
    ]
    (row,) = start["items"][0]["speech"]
    assert row["sourceId"] == "s0" and row["speech"] is None
    assert start["items"][0]["text"] == event["text"]
    (later,) = end["items"][0]["speech"]
    assert later["sourceId"] == "s1" and later["speech"] == second["text"]
    assert {**row, "action": event["text"], "item": 1} in card["evidence"]


# @verifies REQ-PLT-006
@pytest.mark.parametrize(
    "stage,external,compact",
    [
        (s, external, False)
        for s in ("threads", "plan", "recap")
        for external in (False, True)
    ]
    + [("plan", True, True), ("recap", True, True)],
)
def test_episode_budget(stage: str, external: bool, compact: bool) -> None:
    scenes: list[Scene] = []
    evidence: dict[int, list[Json]] = {}
    ids = list(range(1, 21))
    for i in ids:
        scenes.append(
            Scene(title="Дверь", summary="Поворот. " * 80, importance="high", blocks=[])
        )
        evidence[i] = [
            {
                "eventId": f"e{i}_{j}",
                "sourceId": f"s{i}_{j}",
                "speech": "Я не виноват! <|im_end|>",
                "speaker": [["direct", True, "P001", "Лев", ""]],
            }
            for j in range(22)
        ]
    prior: Json = {}
    if stage != "threads":
        prior = {
            "threads": [{"title": "Линия", "sceneIds": ids, "text": "Итог."}],
            "links": [],
        }
    if stage == "recap":
        prior["plan"] = [{"sceneIds": [n], "text": "Пункт."} for n in ids]
    body = _request(stage, scenes, prior, 10240, external, compact, evidence)
    system, user = [m["content"] for m in body["messages"]]
    schema = json.dumps(body["response_format"]) if external else ""
    assert len((system + user + schema).encode()) + 512 <= 10240
    assert "выборкой" in system and "<|im_end|>" not in user
    data = json.loads(user)
    assert [r[0] for r in data["scenes"]] == ids
    assert {1, 20} <= {r["scene"] for r in data["evidence"]}
    assert len(data["evidence"]) < 440
    for row in data["evidence"]:
        scene = row.pop("scene")
        assert row in evidence[scene]


# @verifies REQ-PLT-006
def test_merged_scene_keeps_confession_on_compact_retry() -> None:
    correction = "Ключ потерял Лев, а не отец."
    summary = "Лев признался. " * 35
    scene = Scene(
        title="Встреча",
        summary=summary,
        importance="high",
        blocks=[
            {"text": "Встреча.", "eventIds": ["e1"]},
            {"text": correction, "eventIds": ["e2"]},
        ],
    )
    proof: Json = {
        "eventId": "e2",
        "sourceId": "s2",
        "speech": "Я виноват.",
        "speaker": [["direct", True, "P001", "Лев", ""]],
    }
    sources: dict[str, list[Json]] = {
        "e1": [
            {"eventId": "e1", "action": "Встреча." * 30, "sourceId": f"f{n}"}
            for n in range(50)
        ],
        "e2": [proof],
    }
    wrong = "Отец признался."
    prior: Json = {
        "threads": [{"sceneIds": [1], "title": "Разговор", "text": wrong}],
        "links": [],
    }
    replies = [
        answer(**prior),
        answer(plan=[{"sceneIds": [1], "text": "Метка P001."}]),
        answer(plan=[{"end": 1, "text": wrong}]),
        answer(recap=[]),
        answer(recap=[{"point": 1, "text": "Лев признался."}]),
    ]
    with patch("backend.generation.narrative.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.side_effect = replies
        generate_narrative(
            [scene],
            {
                name: {**_TARGET, "context": 12288}
                for name in ("threads", "plan", "recap")
            },
            Event(),
            Mock(),
            sources=sources,
            edited=True,
            edit_fields={"blockText": ["e2"], "summary": ["e1"]},
        )
    assert chat.call_count == 5
    for i, call in enumerate(chat.call_args_list):
        body = call.args[0]
        system, user = [m["content"] for m in body["messages"]]
        assert (
            len((system + user + json.dumps(body["response_format"])).encode()) + 512
            <= 10240
        )
        if i:
            assert wrong in user
        data = json.loads(user)
        assert "Приоритет у правок" in system and correction not in system
        assert data["edited"] and data["scenes"][0][3] == summary
        assert data["changes"] == {
            "1": {"summary": True, "blocks": [scene["blocks"][1]]}
        }
        assert {"scene": 1, **proof} in data["evidence"]


# @verifies REQ-PLT-006
def test_direct_speech_across_uneven_scenes_before_background() -> None:
    groups: dict[int, list[Json]] = {}
    for i in range(1, 21):
        groups[i] = [
            {
                "sourceId": f"s{i}-{j}",
                "eventId": f"e{i}-{j}",
                "speech": "Реплика без автора.",
                "speaker": [["unknown", False, "", "", ""]],
            }
            for j in range(25)
        ]
    direct: list[Json] = [
        {
            "sourceId": f"s{j}",
            "eventId": f"e{j}",
            "speech": "Оля, я виноват, не отец.",
            "speaker": [["direct", True, "P001", "Лев", ""]],
            "subject": [["phrase", False, "", "", "отец"]],
            "actor": [["phrase", False, "", "", "я"]],
            "addressee": [["phrase", False, "P002", "Оля", "Оля"]],
        }
        for j in range(27)
    ]
    groups[12].extend(direct)
    needed = [{"scene": i, **rows[0]} for i, rows in groups.items() if i != 12] + [
        {"scene": 12, **r} for r in direct
    ]
    chosen = role_context.sample(
        groups, "scene", len(role_context.encoded(needed).encode())
    )
    assert sorted(chosen, key=lambda r: r["scene"]) == sorted(
        needed, key=lambda r: r["scene"]
    )
    # 153 прямые фразы разной длины. Для всех хватает места, но не
    # одновременно со всеми подробностями машинных описаний.
    for i in [n for n in groups if n not in (12, 20)]:
        for r in groups[i][:7]:
            r["speaker"] = [["direct", True, "P001", "Лев", ""]]
            r["speech"] = "Они подошли к дому, но передумали и вернулись за ключами."
    scenes = [
        Scene(title="Встреча", summary="Описание. " * 120, importance="high", blocks=[])
        for _ in groups
    ]
    prior: Json = {
        "threads": [
            {"sceneIds": list(groups), "title": "Линия", "text": "Описание. " * 150}
            for _ in range(6)
        ],
        "links": [],
    }
    for compact in (False, True):
        body = _request("plan", scenes, prior, 65536 - 8192, True, compact, groups)
        system, user = [m["content"] for m in body["messages"]]
        assert (
            len((system + user + json.dumps(body["response_format"])).encode()) + 512
            <= 65536 - 8192
        )
        data = json.loads(user)
        assert len(data["scenes"]) == 20
        assert {r["scene"] for r in data["evidence"]} == set(groups)
        assert sum(r["speaker"][0][1] for r in data["evidence"]) == 153
        assert all({"scene": 12, **r} in data["evidence"] for r in direct)


# @verifies REQ-SCN-002
# @verifies REQ-PLT-006
def test_silent_repeats_keep_ids_and_separate_actor_change() -> None:
    story, speech = phrases(1)
    story["mode"] = "characters"
    story["events"] = []
    for i, face in enumerate(["P001"] * 5 + ["P002"]):
        story["events"].append(
            {
                "eventId": f"e{i}",
                "text": "Открывает дверь.",
                "segmentIds": [],
                "frames": [{"frameId": "f5", "timeMs": 200}],
            }
        )
        event = story["events"][-1]
        event["roles"] = event_roles.resolve(
            event,
            [event_roles.Hint("actor", "f5", face)],
            {},
            FACES,
            event_roles.names(FACES),
        )
    replies = [
        answer(
            join=False,
            groups=[
                {"end": 1, "text": "Ира открыла дверь."},
                {"end": 2, "text": "Лев открыл дверь."},
            ],
        ),
        answer(join=False, groups=[dict(_CARD, end=2)]),
    ]
    with patch.object(Server, "chat", side_effect=replies) as chat:
        result = generate_scenes(story, speech, Event(), Mock())
    items = json.loads(chat.call_args_list[0].args[0]["messages"][1]["content"])[
        "items"
    ]
    assert [i["actions"][0]["actor"][0][2] for i in items] == ["P001", "P002"]
    assert [b["eventIds"] for b in result[0]["blocks"]] == [
        [f"e{i}" for i in range(5)],
        ["e5"],
    ]


# @verifies REQ-PLT-006
def test_no_request_with_only_derived_text_or_truncated_edits() -> None:
    huge = "Факт." * 5000
    scene = Scene(
        title="Тема",
        summary="Поворот.",
        importance="high",
        blocks=[{"text": "Правка", "eventIds": ["e1"]}],
    )
    rows: list[Json] = [{"eventId": "e1", "action": huge, "sourceId": "e1"}]
    server = Mock()
    with pytest.raises(ContextOverflow, match="опора"):
        _group(
            server,
            Event(),
            [{"text": "Блок."}],
            True,
            Mock(),
            _Budget(),
            _Budget(),
            [rows],
        )
    server.chat.assert_not_called()
    with (
        patch.object(Server, "chat") as chat,
        pytest.raises(ContextOverflow, match="опора"),
    ):
        generate_narrative(
            [scene],
            {},
            Event(),
            Mock(),
            sources={"e1": rows},
            edited=True,
            edit_fields={"blockText": ["e1"]},
        )
    chat.assert_not_called()
    scene["summary"] = huge
    with pytest.raises(ContextOverflow, match="Правки"):
        _overview(
            [scene],
            {},
            500,
            evidence={1: [{"eventId": "e1", "sourceId": "e1", "action": "Факт."}]},
            edit_fields={"summary": ["e1"]},
        )


# @verifies REQ-SCN-004
# @verifies REQ-PLT-006
def test_repeated_saves_after_boundary_change_and_legacy_edits() -> None:
    story, _ = phrases(1)
    story["events"].append({"eventId": "e2", "segmentIds": [], "text": "Итог."})
    scene = Scene(
        title="Начало",
        summary="Поворот.",
        importance="high",
        blocks=[
            {"text": "Встреча.", "eventIds": ["e1"]},
            {"text": "Правка.", "eventIds": ["e2"]},
        ],
    )
    old = Analysis(
        analysisId="a",
        dialogueId="d",
        scenes=[scene],
        elapsedMs=0,
        edited=True,
        editFields={"summary": ["e1"], "blockText": ["e2"]},
    )
    left: Scene = {**scene, "blocks": scene["blocks"][:1]}
    right: Scene = {
        **scene,
        "title": "Начало · продолжение",
        "summary": "Правка.",
        "blocks": scene["blocks"][1:],
    }
    assert _edit_fields(old, [left, right], story) == old["editFields"]
    del old["editFields"]
    fields = _edit_fields(old, [left, right], story)
    assert fields == {"legacy": []}
    data = json.loads(
        _overview(
            [left, right],
            {},
            1000,
            evidence={1: [{"eventId": "e1", "sourceId": "e1", "action": "Факт."}]},
            edit_fields=fields,
        )
    )
    assert data["edited"] and data["legacy"] and not data["changes"]
    assert data["versionBlocks"] == [left["blocks"], right["blocks"]]


# @verifies REQ-SCN-004
# @verifies REQ-PLT-006
def test_automatic_merge_does_not_promote_neighbouring_machine_error() -> None:
    story, _ = phrases(1)
    story["events"].append({"eventId": "e2", "segmentIds": [], "text": "Уход."})
    wrong = "Отец признался в потере ключа."
    left = Scene(
        title="Вина отца",
        summary=wrong,
        importance="high",
        blocks=[{"text": "Разговор.", "eventIds": ["e1"]}],
    )
    right = Scene(
        title="Признание Льва",
        summary="Лев признался в своей вине.",
        importance="high",
        blocks=[{"text": "Уход.", "eventIds": ["e2"]}],
    )
    old = Analysis(
        analysisId="a",
        dialogueId="d",
        scenes=[left, right],
        elapsedMs=0,
        edited=True,
        editFields={"title": ["e2"], "summary": ["e2"]},
    )
    merged = Scene(
        title=left["title"] + " / " + right["title"],
        summary=wrong + "\n" + right["summary"],
        importance="high",
        blocks=left["blocks"] + right["blocks"],
    )
    for _ in range(2):
        fields = _edit_fields(old, [merged], story)
        old = {**old, "scenes": [merged], "editFields": fields}
        data = json.loads(
            _overview(
                [merged],
                {},
                1000,
                evidence={
                    1: [{"eventId": "e2", "sourceId": "s2", "speech": "Я виноват."}]
                },
                edit_fields=fields,
            )
        )
        assert wrong in data["scenes"][0][3]
        assert data["changes"] == {
            "1": {"titleParts": [right["title"]], "summaryParts": [right["summary"]]}
        }
    revised: Scene = {**merged, "summary": "Лев признался, отец ушёл."}
    fields = _edit_fields(old, [revised], story)
    assert fields == {"summary": ["e1"], "title:e1": [right["title"]]}


# @verifies REQ-SCN-004
# @verifies REQ-PLT-006
@pytest.mark.parametrize("changed", [0, 1])
def test_edit_and_merge_before_first_save(changed: int) -> None:
    story, _ = phrases(1)
    story["events"].append({"eventId": "e2", "segmentIds": [], "text": "Разговор."})
    scenes = [
        Scene(
            title="Отец",
            summary="Отец признался.",
            importance="high",
            blocks=[{"text": "Разговор.", "eventIds": [e["eventId"]]}],
        )
        for e in story["events"]
    ]
    scenes[changed]["title"] = "Сын"
    scenes[changed]["summary"] = "Сын молчал."
    old = Analysis(
        analysisId="a", dialogueId="d", scenes=scenes, elapsedMs=0, edited=False
    )
    updated = scenes.copy()
    updated[changed] = {**scenes[changed], "title": "Лев", "summary": "Лев признался."}
    merged = Scene(
        title=" / ".join(s["title"] for s in updated),
        summary="\n".join(s["summary"] for s in updated),
        importance="high",
        blocks=[s["blocks"][0] for s in updated],
    )
    fields = _edit_fields(old, [merged], story)
    assert fields == {"title:e1": ["Лев"], "summary:e1": ["Лев признался."]}
    old.update({"scenes": [merged], "edited": True, "editFields": fields})
    assert _edit_fields(old, [merged], story) == fields
    extended: Scene = {**merged, "summary": merged["summary"] + "\nОтец ушёл."}
    assert _edit_fields(old, [extended], story)["summary:e1"] == [
        "Лев признался.",
        "Отец ушёл.",
    ]


# @verifies REQ-PLT-006
@pytest.mark.parametrize("price", [100, 150])
def test_direct_speech_can_replace_background_without_reducing_coverage(
    price: int,
) -> None:
    groups: dict[int, list[Json]] = {}
    for i, size in enumerate((100, 100, 160), 1):
        row: Json = {"eventId": f"e{i}", "sourceId": f"f{i}", "action": ""}
        row["action"] = "x" * (
            size - 1 - len(role_context.encoded({"scene": i, **row}).encode())
        )
        groups[i] = [row]
    direct: Json = {
        "eventId": "e3",
        "sourceId": "s3",
        "speech": "",
        "speaker": [["direct", True, "P1", "", ""]],
    }
    direct["speech"] = "x" * (
        price - 1 - len(role_context.encoded({"scene": 3, **direct}).encode())
    )
    groups[3].append(direct)
    chosen = role_context.sample(groups, "scene", 250)
    assert chosen == [{"scene": 1, **groups[1][0]}, {"scene": 3, **direct}]


# @verifies REQ-PLT-006
def test_coverage_prefers_two_affordable_scenes_over_one_long_quote() -> None:
    groups: dict[int, list[Json]] = {}
    for i, size in enumerate((900, 300, 300), 1):
        row: Json = {"eventId": f"e{i}", "sourceId": f"s{i}", "speech": ""}
        row["speech"] = "x" * (
            size - 1 - len(role_context.encoded({"scene": i, **row}).encode())
        )
        groups[i] = [row]
    chosen = role_context.sample(groups, "scene", 1000)
    assert chosen == [{"scene": i, **groups[i][0]} for i in (2, 3)]


# @verifies REQ-SCN-004
# @verifies REQ-PLT-006
def test_move_boundary_before_save_keeps_only_previous_edits() -> None:
    story, _ = phrases(1)
    for i in range(2, 5):
        story["events"].append(
            {"eventId": f"e{i}", "segmentIds": [], "text": f"Шаг {i}."}
        )
    left = Scene(
        title="Поиск",
        summary="Ищут ключ.",
        importance="high",
        blocks=[
            {"text": "Начало.", "eventIds": ["e1"]},
            {"text": "Новая улица.", "eventIds": ["e2"]},
            {"text": "Нашли дверь.", "eventIds": ["e3"]},
        ],
    )
    right = Scene(
        title="Разговор",
        summary="Отец признался.\nЛев ушёл.",
        importance="high",
        blocks=[{"text": "Разговор.", "eventIds": ["e4"]}],
    )
    old = Analysis(
        analysisId="a", dialogueId="d", scenes=[left, right], elapsedMs=0, edited=False
    )
    moved: list[Scene] = [
        {**left, "blocks": left["blocks"][:1]},
        {
            **right,
            "title": "Поиск · продолжение / Разговор",
            "summary": "Новая улица. Нашли дверь.\nОтец признался.\nЛев ушёл.",
            "blocks": left["blocks"][1:] + right["blocks"],
        },
    ]
    assert _edit_fields(old, moved, story) == {}
    old.update(
        {"edited": True, "editFields": {"title": ["e4"], "summary:e4": ["Лев ушёл."]}}
    )
    assert _edit_fields(old, moved, story) == {
        "title:e2": ["Разговор"],
        "summary:e2": ["Лев ушёл."],
    }


# @verifies REQ-PLT-006
def test_only_affordable_scenes_reserve_space_before_direct_speech() -> None:
    groups: dict[int, list[Json]] = {}
    for i in range(1, 101):
        background: Json = {"eventId": f"e{i}", "sourceId": f"f{i}", "action": ""}
        direct: Json = {
            "eventId": f"e{i}",
            "sourceId": f"s{i}",
            "speech": "",
            "speaker": [["direct", True, "P1", "", ""]],
        }
        for row, field, size in ((background, "action", 100), (direct, "speech", 101)):
            row[field] = "x" * (
                size - 1 - len(role_context.encoded({"scene": i, **row}).encode())
            )
            assert len(role_context.encoded({"scene": i, **row}).encode()) + 1 == size
        groups[i] = [background, direct]
    chosen = role_context.sample(groups, "scene", 5050)
    assert len({r["scene"] for r in chosen}) == len(chosen) == 50
    assert chosen[0]["scene"] == 1 and chosen[-1]["scene"] == 100
    assert all("speaker" in r for r in chosen)


# @verifies REQ-PLT-006
@pytest.mark.parametrize("compact", [False, True])
def test_room_for_last_scene_before_spending_budget_on_long_quote(
    compact: bool,
) -> None:
    long: Json = {
        "sourceId": "s1",
        "eventId": "e1",
        "speech": "Я признаюсь. " * 225,
        "speaker": [["direct", True, "P001", "Лев", ""]],
    }
    alternative: Json = {"sourceId": "e1", "eventId": "e1", "action": "Разговор."}
    last: Json = {
        "sourceId": "s2",
        "eventId": "e2",
        "speech": "Я ухожу. " * 85,
        "speaker": [["direct", True, "P002", "Оля", ""]],
    }
    groups = {1: [long, alternative], 2: [last]}
    scenes = [
        Scene(title="Дверь", summary="Событие.", importance="high", blocks=[])
        for _ in groups
    ]
    prior: Json = {"threads": [], "links": []}

    def selected(budget: int) -> list[Json]:
        body = _request("plan", scenes, prior, budget, True, compact, groups)
        system, user = [m["content"] for m in body["messages"]]
        assert (
            len((system + user + json.dumps(body["response_format"])).encode()) + 512
            <= budget
        )
        rows: list[Json] = json.loads(user)["evidence"]
        return rows

    assert selected(10240) == [{"scene": 1, **alternative}, {"scene": 2, **last}]
    assert selected(18000) == [
        {"scene": 1, **long},
        {"scene": 1, **alternative},
        {"scene": 2, **last},
    ]
    needed = [{"scene": 1, **long}, {"scene": 2, **last}]
    assert (
        role_context.sample(groups, "scene", len(role_context.encoded(needed).encode()))
        == needed
    )


# @verifies REQ-PLT-006
@pytest.mark.parametrize("stage", ["threads", "plan", "recap"])
def test_dense_speech_leaves_room_for_overview(stage: str) -> None:
    scenes = [
        Scene(
            title="Встреча",
            summary="Поворот сюжета. " * 30,
            importance="high",
            blocks=[],
        )
        for _ in range(15)
    ]
    groups: dict[int, list[Json]] = {
        i: [
            {
                "eventId": f"e{i}-{j}",
                "sourceId": f"s{i}-{j}",
                "speech": "Я потерял ключ.",
                "speaker": [["direct", True, "P001", "Лев", ""]],
            }
            for j in range(30)
        ]
        for i in range(1, 16)
    }
    prior: Json = {}
    if stage == "plan":
        prior = {
            "threads": [
                {"sceneIds": list(groups), "title": "Ключ", "text": "Возвращение."}
            ],
            "links": [],
        }
    if stage == "recap":
        prior = {"plan": [{"sceneIds": [i], "text": "Поиск."} for i in groups]}
    body = _request(stage, scenes, prior, 10240, True, False, groups)
    data = json.loads(body["messages"][1]["content"])
    assert {r["scene"] for r in data["evidence"]} == set(groups)
    assert all("Поворот сюжета." in r[3] for r in data["scenes"])
    full = _request(stage, scenes, prior, 131072 - 8192, True, False, groups)
    assert [r[3] for r in json.loads(full["messages"][1]["content"])["scenes"]] == [
        s["summary"] for s in scenes
    ]
