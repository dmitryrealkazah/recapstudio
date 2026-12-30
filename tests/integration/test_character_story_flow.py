import json
import os
from base64 import b64decode
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from backend.cache.files import Files
from backend.cast import store
from backend.contracts.generation import Segment, Transcript
from backend.generation.speakers import _Evidence
from backend.generation.speakers_audio import Voice
from backend.generation.story_frames import StoryBatch
from backend.generation.voice_map import _summaries
from backend.inference.server import Server
from backend.ipc.dialogue_commands import read, run, selection
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg
from tests.integration.test_cast_store_flow import _faces, _save
from tests.integration.test_dialogue_flow import answer
from tests.unit.test_character_story import _frame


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
                {"text": "Дверь закрылась.", "sourceIds": ["F3"], "roles": []},
                {
                    "text": "Анна передала мужчине ключ.",
                    "sourceIds": ["F2", "F1"],
                    "roles": [{"role": "actor", "source": "F2", "value": "P001"}],
                },
                {"text": "Анна достала ключ.", "sourceIds": ["F1"], "roles": []},
                {"text": "Кто-то обещал вернуться.", "sourceIds": ["S1"], "roles": []},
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
            events=[
                {"text": "Анна обещала вернуться.", "sourceIds": ["S1"], "roles": []}
            ]
        )
        chat.side_effect = [ungrounded, scene, script]
        ready = run(choice, "r", Event(), Mock(), os.replace)
        assert ready["event"] == "dialogueGenerated"
        result = read(choice)
        assert result and result["castId"] == store.cast_id(project)
        assert "voiceModel" not in result and all(
            "speakers" not in e for e in result["events"]
        )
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
        # @verifies REQ-CAST-012
        item = first.args[0]["response_format"]["json_schema"]["schema"]["properties"][
            "events"
        ]["items"]
        assert "roles" in item["required"] and "roles" not in str(script_call)
        assert speech["roles"]["speaker"][0]["basis"] == "unknown"
        assert action["roles"]["actor"] == [
            {
                "sourceId": "f50",
                "basis": "frame",
                "faceId": "P001",
                "name": "Анна",
                "quote": "",
                "confirmed": False,
            }
        ]
        assert not action["roles"]["speaker"] and not alone["roles"]["actor"]
        assert not any(door["roles"].values())
        raw = files.get(choice.key)
        assert raw
        for update in (
            {"sourceId": "f83"},
            {"confirmed": True},
            {"name": "Подмена"},
            {"faceId": "P003"},
        ):
            forged = json.loads(raw)
            forged["events"][1]["roles"]["actor"][0].update(update)
            files.put(choice.key, json.dumps(forged).encode())
            assert read(choice) is None
        legacy = json.loads(raw)
        for entry in legacy["events"]:
            del entry["roles"]
        files.put(choice.key, json.dumps(legacy).encode())
        assert read(choice) == legacy
        files.put(choice.key, raw)
        assert read(choice) == result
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
        leak = answer(
            events=[{"text": "P001 вошла.", "sourceIds": ["F1"], "roles": []}]
        )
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
                    {
                        "text": "Кто-то обещал вернуться.",
                        "sourceIds": ["S1"],
                        "roles": [],
                    },
                    {"text": "Женщина достала ключ.", "sourceIds": ["F1"], "roles": []},
                ]
            ),
            answer(
                events=[{"text": "Дверь закрылась.", "sourceIds": ["F2"], "roles": []}]
            ),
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


# @verifies REQ-CAST-010
# @verifies REQ-FACT-012
def test_direct_binding_requires_its_group_on_evidence_frame(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    _save(project, _faces())
    segment = Segment(segmentId="s551", startMs=4900, endMs=5500, text="Пора.")
    speech = Transcript(
        transcriptId="t",
        streamIndex=2,
        title="ASR",
        bundleId="b",
        revision="r",
        segments=[segment],
    )
    for gid in ("P001", "P002"):
        version = store.cast_id(project)
        assert version
        row = dict(
            segment,
            basis="direct",
            status="candidate",
            faceId=gid,
            frameIds=["f123"],
            reason="Губы",
        )
        store.automate(
            project,
            version,
            os.replace,
            names={},
            dialogues={
                "voiceModel": "tracks",
                "transcriptId": "t",
                "speakers": [row],
            },
        )
        _, voices = store.story_sources(project, speech)
        if gid == "P001":
            assert voices and voices.sources["s551"]["faceId"] == gid
            assert not voices.sources["s551"]["name"]
        else:
            assert voices is None


# @verifies REQ-FACT-010
def test_profile_requires_independent_direct_support_despite_outlier(
    tmp_path: Path,
) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    ids = ["P001"] * 6 + ["P002"]
    faces = [
        dict(
            _faces()[0],
            frame=i * 25,
            faceId=f"f{i * 25}:1",
            groupId=gid,
            timeMs=i * 1000,
        )
        for i, gid in enumerate(ids)
    ]
    _save(project, faces)
    segments = [
        Segment(segmentId=f"s{i}", startMs=i * 1000, endMs=i * 1000 + 800, text="Пора.")
        for i in range(8)
    ]
    speech = Transcript(
        transcriptId="t",
        streamIndex=2,
        title="ASR",
        bundleId="b",
        revision="r",
        segments=segments,
    )
    evidence = [_Evidence([f"f{i * 25}"], {gid: ""}) for i, gid in enumerate(ids)]
    rows = _summaries(
        segments,
        [Voice("v2", frozenset(range(0, 800, 20)), "")] * 8,
        [*evidence, _Evidence()],
    )
    assert [r["basis"] for r in rows] == ["direct"] * 6 + ["unknown", "profile"]
    for row in rows:
        row.pop("name")
    for change in ({}, {"faceId": "P002"}, {"voice": "v3"}):
        version = store.cast_id(project)
        assert version
        store.automate(
            project,
            version,
            os.replace,
            names={},
            dialogues={
                "voiceModel": "tracks",
                "transcriptId": "t",
                "speakers": [*rows[:-1], {**rows[-1], **change}],
            },
        )
        _, voices = store.story_sources(project, speech)
        if change:
            assert voices is None
        else:
            assert voices and voices.sources["s7"]["faceId"] == "P001"
            assert voices.sources["s6"]["faceId"] == ""


# @verifies REQ-CAST-010
# @verifies REQ-FACT-006
def test_saved_speech_and_visible_action(tmp_path: Path) -> None:
    film = tmp_path / "film.mkv"
    film.write_bytes(b"film")
    project = create_project(tmp_path, Draft("Серия", 5, film))
    faces = _faces()
    faces[0]["groupId"] = "P004"
    faces.append(dict(faces[0], frame=25, faceId="f25:1", timeMs=1000))
    _save(project, faces)
    segments = (
        Segment(segmentId="s551", startMs=4900, endMs=5500, text="Вернусь."),
        Segment(segmentId="s552", startMs=7700, endMs=8300, text="Поздно."),
        Segment(segmentId="s553", startMs=8400, endMs=8900, text="Хорошо."),
    )
    speech = Transcript(
        transcriptId="t",
        streamIndex=2,
        title="ASR",
        bundleId="b",
        revision="r",
        segments=[
            Segment(segmentId="s550", startMs=800, endMs=1500, text="Пора."),
            *segments,
        ],
    )
    voice = Voice("SPEAKER_07", frozenset(range(0, 500, 20)), "")
    saved_rows = _summaries(
        speech["segments"],
        [voice] * 4,
        [
            _Evidence(["f25"], {"P004": ""}),
            _Evidence(["f123"], {"P004": ""}),
            _Evidence(["f200"]),
            _Evidence(["f200"], unstable=True),
        ],
    )
    for row in saved_rows:
        row.pop("name")
    rows = saved_rows[1:]
    assert [r["basis"] for r in rows] == ["direct", "profile", "unknown"]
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
            "streamIndex": 2,
            "speakers": saved_rows,
        },
    )
    for gid, name in (("P004", "Отец"), ("P001", "Елена")):
        store.edit(
            project,
            {
                "castId": store.cast_id(project),
                "action": "rename",
                "id": gid,
                "name": name,
            },
        )

    choice = selection(project, {"transcriptId": "t", "mode": "characters"}, False)
    batch = StoryBatch((_frame(200),), segments, 4800, 9000)
    scene = answer(
        events=[
            {"sourceIds": ["S1"], "text": "Мужчина обещал вернуться.", "roles": []},
            {
                "sourceIds": ["S2", "F1"],
                "text": "Речь шла о позднем возвращении.",
                "roles": [],
            },
            {"sourceIds": ["S3"], "text": "Собеседник согласился.", "roles": []},
        ]
    )
    script = answer(
        lines=[{"eventIds": ["e1", "e3"], "text": "Мужчина обещал вернуться."}]
    )
    with (
        patch(
            "backend.ipc.dialogue_commands.read_transcript_by_id", return_value=speech
        ),
        patch(
            "backend.generation.visual_story.story_batches",
            return_value=nullcontext((1, [batch])),
        ),
        patch.object(Server, "_start"),
        patch.object(Server, "close"),
        patch.object(Server, "chat") as chat,
    ):
        chat.side_effect = [
            answer(
                events=[
                    {"sourceIds": ["S2", "F1"], "text": "Елена ответила.", "roles": []}
                ]
            ),
            answer(
                events=[{"sourceIds": ["S3"], "text": "Отец согласился.", "roles": []}]
            ),
            scene,
            script,
        ]
        assert (
            run(choice, "r", Event(), Mock(), os.replace)["event"]
            == "dialogueGenerated"
        )
        result = read(choice)
        assert (
            result
            and result["voiceModel"] == "community"
            and result["streamIndex"] == 2
        )
        first, retry, neutral, draft = chat.call_args_list
        data = json.loads(first.args[0]["messages"][1]["content"][0]["text"])
        assert "s551" not in str(data) and "f123" not in str(data)
        assert "SPEAKER_07" not in str(chat.call_args_list)
        assert data["faces"] == {"F1": {"P001": "Елена"}}
        assert retry.args[0]["messages"][1] == first.args[0]["messages"][1]
        assert "Отец" not in str(neutral) and "P004" not in str(draft)
        # @verifies REQ-FACT-012
        # @verifies REQ-FACT-010
        direct, profile, unknown = result["events"]
        # @verifies REQ-CAST-012
        assert [e["roles"]["speaker"][0]["confirmed"] for e in result["events"]] == [
            True,
            False,
            False,
        ]
        files = Files(project)
        original = files.get(choice.key)
        assert original
        forged_profile = json.loads(original)
        altered = forged_profile["events"][1]
        altered["speakers"][0].update(basis="direct", frameIds=["f123"])
        altered["roles"]["speaker"][0].update(basis="direct", confirmed=True)
        files.put(choice.key, json.dumps(forged_profile).encode())
        assert read(choice) is None
        files.put(choice.key, original)
        assert direct["characters"] == [] and direct["speakers"][0]["frameIds"] == [
            "f123"
        ]
        assert profile["characters"] == [{"id": "P001", "name": "Елена"}]
        assert unknown["speakers"][0]["faceId"] == ""
        for i, event in enumerate(result["events"]):
            (source,) = event["speakers"]
            hint = data["speakers"][f"S{i + 1}"]
            assert hint == {
                "faceId": rows[i]["faceId"],
                "name": "Отец" if i < 2 else "",
                "basis": rows[i]["basis"],
                "reason": rows[i]["reason"],
            }
            assert source == {**segments[i], **hint, "frameIds": rows[i]["frameIds"]}

        stop = Event()
        chat.side_effect = [scene]
        assert (
            run(choice, "r", stop, lambda _: stop.set(), os.replace)["event"]
            == "stopped"
        )
        assert read(choice) == result
        chat.side_effect = [
            scene,
            answer(lines=[{"eventIds": ["e1", "e3"], "text": "SPEAKER_00 ответил."}]),
        ]
        assert run(choice, "r", Event(), Mock(), os.replace)["event"] == "failed"
        assert read(choice) == result
        for change in (
            {"text": "Другое"},
            {"segmentId": "s1"},
            {"startMs": 4901},
            {"endMs": 5501},
        ):
            with patch.dict(segments[0], change):
                assert store.story_sources(project, speech)[1] is None
                assert read(choice) is None
        for update in ({"streamIndex": 3}, {"transcriptId": "other"}):
            with patch.dict(speech, update):
                assert store.story_sources(project, speech)[1] is None
        assert read(choice) == result
        saved = Files(project).get(choice.key)
        chat.side_effect = [scene, script]

        def exclude(_: object) -> None:
            store.edit(
                project,
                {
                    "castId": store.cast_id(project),
                    "id": "P004",
                    "action": "exclude",
                    "excluded": True,
                },
            )

        assert run(choice, "r", Event(), exclude, os.replace)["event"] == "failed"
        assert Files(project).get(choice.key) == saved
        assert store.story_sources(project, speech)[1] is None
        assert read(choice) is None
