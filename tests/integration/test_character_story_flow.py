import json
import os
from base64 import b64decode
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from backend.cache.files import Files
from backend.cast import store
from backend.inference.server import Server
from backend.ipc.dialogue_commands import read, run, selection
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg
from tests.integration.test_dialogue_flow import answer


# @verifies REQ-CAST-006
# @verifies REQ-GEN-016
def test_cast_snapshot_and_other_modes(tmp_path: Path) -> None:
    film = tmp_path / "Серия.mkv"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=320x180:r=25:d=4",
        "-c:v",
        "libx264",
        str(film),
    )
    csv = tmp_path / "source.csv"
    csv.write_bytes(b"00:00:00.010;dialogue\n")
    sources = (film.read_bytes(), csv.read_bytes())
    project = create_project(tmp_path, Draft("Серия", 5, film, csv))
    files = Files(project)
    choices = [
        selection(project, {"transcriptId": "t", "mode": m}, False)
        for m in ("dialogue", "multimodal", "characters")
    ]
    choice = choices[-1]
    for old in choices[:2]:
        files.put(old.key, json.dumps({"transcriptId": "t", "mode": old.mode}).encode())
    transcript = {
        "transcriptId": "t",
        "segments": [
            {"segmentId": "s7", "startMs": 10, "endMs": 200, "text": "Вернусь."}
        ],
    }
    with (
        patch(
            "backend.ipc.dialogue_commands.read_transcript_by_id",
            return_value=transcript,
        ),
        patch.object(Server, "_start") as start,
        patch.object(Server, "close"),
        patch.object(Server, "chat") as chat,
    ):
        missing = run(choice, "r", Event(), Mock(), os.replace)
        assert (
            missing["event"] == "failed" and "Персонажи" in missing["error"]["message"]
        )
        start.assert_not_called()
        faces = [
            {
                "frame": i,
                "faceId": f"f{i}:{n}",
                "groupId": f"P00{n}",
                "timeMs": i * 40,
                "box": [0.2 * n, 0.2, 0.15, 0.3],
                "quality": 0.8,
                "jpeg": "YWJj",
            }
            for i, n in ((16, 1), (50, 1), (50, 2), (83, 3))
        ]
        store.save(project, store.film_key(project), faces, Event(), os.replace)
        store.edit(
            project,
            {
                "castId": store.cast_id(project),
                "action": "exclude",
                "id": "P003",
                "excluded": True,
            },
        )

        def rename(name: str) -> None:
            store.edit(
                project,
                {
                    "castId": store.cast_id(project),
                    "action": "rename",
                    "id": "P001",
                    "name": name,
                },
            )

        rename("Анна")
        scene = answer(
            events=[
                {"text": "Дверь закрылась.", "sourceIds": ["F3"]},
                {"text": "Анна передала мужчине ключ.", "sourceIds": ["F2", "F1"]},
                {"text": "Анна достала ключ.", "sourceIds": ["F1"]},
                {"text": "Кто-то обещал вернуться.", "sourceIds": ["S1"]},
            ]
        )
        script = answer(
            lines=[
                {
                    "text": "Анна передала ключ, и дверь закрылась.",
                    "eventIds": ["e2", "e4"],
                }
            ]
        )
        ungrounded = answer(
            events=[{"text": "Анна обещала вернуться.", "sourceIds": ["S1"]}]
        )
        chat.side_effect = [ungrounded, scene, script]
        ready = run(choice, "r", Event(), Mock(), os.replace)
        assert ready["event"] == "dialogueGenerated"
        result = read(choice)
        assert result and result["castId"] == store.cast_id(project)
        assert result["mode"] == "characters" and result["elapsedMs"] >= 0
        # @verifies REQ-GEN-005
        speech, action, alone, door = result["events"]
        assert speech["segmentIds"] == ["s7"] and speech["characters"] == []
        assert action["frames"] == [
            {"frameId": "f16", "timeMs": 640},
            {"frameId": "f50", "timeMs": 2000},
        ]
        assert action["characters"] == [
            {"id": "P001", "name": "Анна"},
            {"id": "P002", "name": ""},
        ]
        assert alone["characters"] == [{"id": "P001", "name": "Анна"}]
        assert door["characters"] == []
        first, retry, script_call = chat.call_args_list
        system, user = first.args[0]["messages"]
        assert retry.args[0]["messages"][1] == user
        assert "Анна" not in retry.args[0]["messages"][0]["content"]
        assert "не определяй говорящего" in system["content"]
        parts = user["content"]
        assert json.loads(parts[0]["text"])["faces"] == {
            "F1": {"P001": "Анна"},
            "F2": {"P001": "Анна", "P002": ""},
            "F3": {},
        }
        pictures = [b64decode(p["image_url"]["url"].split(",")[1]) for p in parts[2::2]]
        assert len(set(pictures)) == 3
        # @verifies REQ-GEN-011
        assert "P001" not in str(script_call)
        assert "Анна обещала" not in str(script_call)
        # @verifies REQ-GEN-015
        # @verifies REQ-GEN-016
        # Два сбоя на группе, затем на одиночном F1 с речью.
        leak = answer(events=[{"text": "P001 вошла.", "sourceIds": ["F1"]}])
        failures = [ungrounded, leak, ungrounded, ungrounded]
        chat.side_effect = [*failures, ungrounded]
        rejected = run(choice, "r", Event(), Mock(), os.replace)
        assert rejected["event"] == "failed"
        assert "00:00:00.000" in rejected["error"]["message"]
        assert read(choice) == result
        assert (film.read_bytes(), csv.read_bytes()) == sources

        chat.side_effect = [
            *failures,
            answer(
                events=[
                    {"text": "Кто-то обещал вернуться.", "sourceIds": ["S1"]},
                    {"text": "Женщина достала ключ.", "sourceIds": ["F1"]},
                ]
            ),
            answer(events=[{"text": "Дверь закрылась.", "sourceIds": ["F2"]}]),
            answer(
                lines=[
                    {
                        "text": "Женщина достала ключ, и дверь закрылась.",
                        "eventIds": ["e2", "e3"],
                    }
                ]
            ),
        ]
        recovered = run(choice, "r", Event(), Mock(), os.replace)
        assert recovered["event"] == "dialogueGenerated"
        result = read(choice)
        assert (
            result
            and result["mode"] == "characters"
            and result["castId"] == store.cast_id(project)
        )
        speech, action, door = result["events"]
        assert speech["characters"] == [] and speech["segmentIds"] == ["s7"]
        assert action["characters"] == [{"id": "P001", "name": "Анна"}]
        assert action["text"] == "Женщина достала ключ."
        assert door["frames"] == [{"frameId": "f83", "timeMs": 3320}]
        assert result["lines"][0]["eventIds"] == ["e2", "e3"]
        assert (film.read_bytes(), csv.read_bytes()) == sources
        saved = files.get(choice.key)
        chat.side_effect = [
            scene,
            answer(lines=[{"text": "P999 ушёл.", "eventIds": ["e4"]}]),
        ]
        invalid = run(choice, "r", Event(), Mock(), os.replace)
        assert (
            invalid["event"] == "failed" and "ID рамки" in invalid["error"]["message"]
        )
        assert read(choice) == result
        chat.side_effect = [scene, script]
        changed = run(
            choice,
            "r",
            Event(),
            lambda p: rename("Мария") if p["current"] == 1 else None,
            os.replace,
        )
        assert changed["event"] == "failed" and "Каталог" in changed["error"]["message"]
        assert files.get(choice.key) == saved
        assert read(choice) is None
        for old in choices[:2]:
            restored = read(old)
            assert restored and restored["mode"] == old.mode
