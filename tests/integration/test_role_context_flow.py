"""Команды «Сюжета» с настоящими версиями и подменой только ответов модели."""

import json
import os
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from backend.cache.files import Files
from backend.cast import store
from backend.contracts.generation import StoryEvent
from backend.generation import event_roles
from backend.generation.transcription import _key
from backend.inference.server import Server
from backend.ipc import dialogue_commands, narrative_commands, scene_commands
from backend.project import Draft, create_project
from tests.integration.test_dialogue_flow import answer
from tests.integration.test_facts_flow import _sources
from tests.integration.test_speech_model_ipc import BUNDLES


# @verifies REQ-PLT-006
# @verifies REQ-SCN-004
def test_selected_roles_survive_wrong_thread_and_plan(tmp_path: Path) -> None:
    film = tmp_path / "Эпизод.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story, speech = _sources(2)
    model = BUNDLES[0].model
    speech.update({"bundleId": model.bundle_id, "revision": model.revision})
    first, second = speech["segments"]
    first["text"] = "Отец не виноват. Это я потерял ключ."
    second["text"] = "Я вернулся за ним."
    Files(project).put(_key(film, 0, model), json.dumps(speech).encode())
    face = {
        "faceId": "f0:1",
        "groupId": "P001",
        "frame": 0,
        "timeMs": 0,
        "box": [0.1, 0.1, 0.2, 0.2],
        "quality": 0.8,
        "jpeg": "YWJj",
    }
    store.save(project, store.film_key(project), [face], Event(), os.replace)
    version = store.cast_id(project)
    assert version
    store.automate(
        project,
        version,
        os.replace,
        names={},
        dialogues={
            "voiceModel": "community",
            "transcriptId": "t",
            "streamIndex": 0,
            "speakers": [
                dict(
                    seg,
                    basis="direct",
                    status="candidate",
                    faceId="P001",
                    frameIds=["f0"],
                    reason="Прямое совпадение",
                )
                for seg in speech["segments"]
            ],
        },
    )
    store.edit(
        project,
        {
            "castId": store.cast_id(project),
            "action": "rename",
            "id": "P001",
            "name": "Лев",
        },
    )
    (story["castId"], annotations), voices = store.story_sources(project, speech)
    assert voices
    story.update({"mode": "characters", "streamIndex": 0, "voiceModel": "community"})
    story["events"].append(
        StoryEvent(eventId="e2", segmentIds=["s1"], text="Возвращение.")
    )
    for event, seg in zip(story["events"], speech["segments"], strict=True):
        event["characters"] = []
        event["speakers"] = [voices.sources[seg["segmentId"]]]
        hints = [event_roles.Hint("subject", "s0", "Отец")] if seg is first else []
        event["roles"] = event_roles.resolve(
            event,
            hints,
            {seg["segmentId"]: seg},
            annotations,
            event_roles.names(annotations),
        )
    parent = dialogue_commands.Selection(project, "t", "d", "characters")
    Files(project).put(parent.key, json.dumps(story).encode())
    choice = scene_commands.Selection(parent, None)
    wrong = "Отец признался в потере ключа."
    card = {"title": "Ключ", "summary": wrong, "importance": "high"}
    point = {"sceneIds": [1, 2], "text": wrong}
    replies = [
        answer(join=False, groups=[{"end": 2, "text": wrong}]),
        answer(join=False, groups=[dict(end=1, **card)]),
        answer(threads=[dict(title="Потеря", **point)], links=[]),
        answer(plan=[point]),
        answer(recap=[{"sceneIds": [1, 2], "text": "Лев признался в потере ключа."}]),
    ]
    with patch.object(Server, "chat", side_effect=replies) as chat:
        ready = scene_commands.run(choice, "a", Event(), Mock(), choice.publish)
        assert ready["event"] == "scenesReady", ready
        old = replace(choice, analysis_id=ready["analysisId"])
        edited = scene_commands.save(
            old,
            [
                dict(
                    card,
                    summary="Правка сцены",
                    blocks=[{"text": "Правка блока", "eventIds": ["e1"]}],
                ),
                dict(card, blocks=[{"text": "Итог", "eventIds": ["e2"]}]),
            ],
        )
        stale = narrative_commands.run(
            narrative_commands.Selection(old, {}), "b", Event(), Mock(), os.replace
        )
        assert stale["event"] == "failed"
        current = replace(old, analysis_id=edited["analysisId"])
        assert "editFields" not in edited and scene_commands.read(current) == edited
        edited["scenes"][1]["title"] = "Новый итог"
        again = scene_commands.save(current, edited["scenes"])
        selected = narrative_commands.Selection(
            replace(old, analysis_id=again["analysisId"]), {}
        )
        result = narrative_commands.run(selected, "c", Event(), Mock(), os.replace)
        assert result["event"] == "narrativeReady", result
    assert chat.call_count == 5
    for i, call in enumerate(chat.call_args_list):
        system, user = [m["content"] for m in call.args[0]["messages"]]
        assert "Не переноси признание" in system and first["text"] not in system
        data = json.loads(user)
        rows = data["items"][0]["speech"] if i == 0 else data["evidence"]
        (row,) = [r for r in rows if r.get("sourceId") == "s0"]
        assert row["eventId"] == "e1" and row["speech"] == first["text"]
        assert row["speaker"] == [["direct", True, "P001", "Лев", ""]]
        assert (
            row["subject"] == [["phrase", False, "", "", "Отец"]] and "actor" not in row
        )
        if i >= 2:
            assert row["scene"] == 1
            assert all(r["scene"] == 2 for r in rows if r.get("eventId") == "e2")
            assert "Правка блока" in user and "Правка сцены" in user
            assert data["edited"] and not data["legacy"]
            assert data["changes"]["1"] == {
                "summary": True,
                "blocks": [{"text": "Правка блока", "eventIds": ["e1"]}],
            }
            assert data["changes"]["2"]["title"] is True
            assert "Приоритет у правок" in system
        if i == 3:
            assert data["threads"][0][-1] == wrong
        if i == 4:
            assert data["plan"][0][-1] == wrong
    stored = narrative_commands.read(selected)
    assert stored and "evidence" not in stored and "Лев" in str(stored["recap"])
