import json
from base64 import b64decode
from collections.abc import Callable
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from backend.contracts.generation import Dialogue, Segment, Transcript
from backend.generation.dialogue import Json, _Budget
from backend.generation.recheck import generate_recheck
from backend.inference.local_api import Target
from backend.inference.server import Cancelled, ServerError
from backend.project import Draft, create_project
from tests.fixtures.vertical import ffmpeg


def _speech() -> Transcript:
    return Transcript(
        transcriptId="t",
        bundleId="b",
        revision="r",
        title="Тест",
        streamIndex=0,
        segments=[],
    )


def _reply(**fields: object) -> Json:
    result: Json = {
        "status": "uncertain",
        "answer": "Надпись не читается.",
        "speaker": "",
        "addressee": "",
        "subject": "",
        "actor": "",
        "knowledge": "",
        "level": "",
        "correction": "",
        "alternatives": [],
        "segmentIds": [],
        "eventIds": ["e2"],
        "sceneIds": [],
        "frameIds": [],
    }
    result.update(fields)
    return {
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(result)}}
        ]
    }


# @verifies REQ-REV-002
# @verifies REQ-CAST-006
def test_silent_short_action_between_anchors(tmp_path: Path) -> None:
    film = tmp_path / "Немая сцена.mkv"
    ffmpeg(
        "-itsoffset",
        "1.2",
        "-f",
        "lavfi",
        "-i",
        "color=blue:s=320x180:r=25:d=6,drawbox=x=80:y=50:w=160:h=80:color=red:t=fill:enable='between(n,75,76)'",
        "-c:v",
        "libx264",
        str(film),
    )
    project = create_project(tmp_path, Draft("Серия", 5, film))
    story = Dialogue(
        mode="characters",
        castId="v1",
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e2",
                "text": "Виден документ.",
                "segmentIds": [],
                "frames": [
                    {"frameId": "f50", "timeMs": 2000},
                    {"frameId": "f100", "timeMs": 4000},
                ],
            }
        ],
    )

    stop = Event()
    speech = _speech()

    def run() -> Json:
        return generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Что видно?",
            True,
            None,
            None,
            None,
            None,
            stop,
            Mock(),
        )

    face = {"id": "P001", "name": "Ира", "box": [0.1, 0.1, 0.2, 0.2]}
    with (
        patch("backend.cast.store.annotations") as annotations,
        patch("backend.generation.recheck.Server") as server,
    ):
        annotations.return_value = ("other", {})
        with pytest.raises(ValueError, match="Каталог"):
            run()
        server.assert_not_called()
        annotations.return_value = ("v1", {75: [face]})
        chat = server.return_value.__enter__.return_value.chat
        chat.return_value = _reply(
            status="confirmed", answer="Виден красный прямоугольник.", frameIds=["f75"]
        )
        result = run()
        chat.assert_called_once()
        parts = chat.call_args.args[0]["messages"][1]["content"]
        data = json.loads(parts[0]["text"])
        assert data["speech"] == []
        assert [(f["frameId"], f["faces"]) for f in data["frames"] if f["faces"]] == [
            ("f75", [face])
        ]
        assert [p["image_url"]["url"] for p in parts if p["type"] == "image_url"] == [
            "data:image/png;base64," + f["png"] for f in result["frames"]
        ]
        assert result["frameIds"] == ["f75"]
        assert [f["timeMs"] for f in result["frames"] if f["original"]] == [2000, 4000]
        red = []
        for frame in result["frames"]:
            assert 2000 <= frame["timeMs"] <= 4000
            image = cv2.imdecode(
                np.frombuffer(b64decode(frame["png"]), np.uint8), cv2.IMREAD_COLOR
            )
            assert image is not None
            if image[90, 160, 2] > 200:
                red.append((frame["timeMs"], frame["original"]))
        assert red == [(3000, False)]
        speech["segments"] = [
            Segment(segmentId="s1", startMs=1960, endMs=2000, text="Смотри!")
        ]
        story["events"][0]["segmentIds"] = ["s1"]
        story["events"][0]["frames"] = [
            {"frameId": "f50", "timeMs": 2000},
            {"frameId": "f54", "timeMs": 2160},
        ]
        chat.return_value = _reply(frameIds=["f52"])
        widened = run()
        assert [(f["timeMs"], f["original"]) for f in widened["frames"]] == [
            (1960, False),
            (2000, True),
            (2080, False),
            (2160, True),
        ]
        speech["segments"] = []
        story["events"][0]["segmentIds"] = []
        story["events"][0]["frames"] = [{"frameId": "f5", "timeMs": 200}]
        chat.return_value = _reply(frameIds=["f5"])
        unclear = run()
        assert unclear["status"] == "uncertain" and not unclear["correction"]
        assert (unclear["startMs"], unclear["endMs"]) == (0, 1200)
        assert all(0 <= f["timeMs"] < 1200 for f in unclear["frames"])
        story["events"][0]["frames"] = [{"frameId": "f5", "timeMs": 201}]
        with pytest.raises(ValueError, match="Опорный"):
            run()
        story["events"][0]["frames"] = [{"frameId": "f149", "timeMs": 5960}]
        with patch("backend.generation.recheck_frames.decode") as decode:

            def cancel(*args: object, checkpoint: Callable[[], None]) -> None:
                stop.set()
                checkpoint()

            decode.side_effect = cancel
            with pytest.raises(Cancelled):
                run()
            assert decode.call_args.args[1][-1] == 149
            assert chat.call_count == 3


# @verifies REQ-REV-003
# @verifies REQ-GEN-002
def test_text_context_across_scene_boundary_without_video(tmp_path: Path) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    words = {
        332: "У нас с Аллой",
        333: "будет ребёнок.",
        341: "Он откладывал встречу с Олей.",
        345: "С Олей.",
        346: "Она",
        347: "Что?",
        348: "Она беременна.",
        349: "Ты уверен?",
    }
    speech["segments"] = [
        Segment(
            segmentId=f"s{i}",
            startMs=i * 2250,
            endMs=i * 2250 + 2000,
            text=words.get(i, "Да."),
        )
        for i in range(300, 350)
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {
                "eventId": "e1",
                "text": "Разговор о ребёнке.",
                "segmentIds": ["s332", "s333"],
            },
            {
                "eventId": "e2",
                "text": "Он уверен, что Оля беременна.",
                "segmentIds": ["s348"],
            },
        ],
    )
    analysis = {
        "scenes": [
            {
                "title": "Известие",
                "summary": "Ожидают ребёнка",
                "blocks": [{"eventIds": ["e1"]}],
            },
            {
                "title": "Встреча",
                "summary": "Новость об Оле",
                "blocks": [{"eventIds": ["e2"]}],
            },
            *[
                {"title": "Другая сцена", "summary": "В пути", "blocks": []}
                for _ in range(3)
            ],
            {"title": "Эпилог", "summary": "Признание", "blocks": []},
        ]
    }
    narrative = {
        "recap": [
            {"sceneIds": [2], "text": "Пересказ разговора."},
            {"sceneIds": [1], "text": "Другой текст."},
        ]
    }
    changes = [
        {"scene": 2, "kind": "belief", "text": "Он подозревает."},
        {"scene": 6, "kind": "knowledge", "text": "Он слышит признание."},
    ]
    warnings = [{"sceneIds": [2, 6], "text": "Когда брат узнал правду?"}]
    continuity = {
        "histories": [{"name": "Брат", "changes": changes, "warnings": warnings}]
    }
    target = Target(
        baseUrl="http://127.0.0.1:8080/v1", model="test", context=12288, reasoning="off"
    )
    with (
        patch("backend.generation.recheck.connect") as connect,
        patch("backend.generation.recheck_frames.admit") as admit,
    ):
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = _reply(
            answer="Голос за кадром не опознан.",
            knowledge="Подозрение, не знание до признания.",
            alternatives=["Алла: ждут ребёнка.", "Оля: упомянута перед местоимением."],
            segmentIds=["s332", "s333", "s345", "s348"],
            sceneIds=[1, 2, 6],
        )
        result = generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Кто говорит и о ком?",
            False,
            target,
            analysis,
            narrative,
            continuity,
            Event(),
            Mock(),
        )
        admit.assert_not_called()
        chat.assert_called_once()
        assert connect.call_args.args[0] == target
        request = chat.call_args.args[0]
        assert request["response_format"]["json_schema"]["strict"]
        data = json.loads(request["messages"][1]["content"])
        assert data["sceneId"] == 2 and data["scenes"][1]["title"] == "Встреча"
        assert data["histories"][0]["changes"] == changes
        assert data["histories"][0]["warnings"] == warnings
        assert [s["sceneId"] for s in data["scenes"]] == [1, 2, 3, 6]
        assert data["scenes"][-1]["summary"] == "Признание"
        assert result["sceneIds"] == [1, 2, 6]
        assert data["recap"] == ["Пересказ разговора."]
        assert data["speech"][-18:] == speech["segments"][-18:]
        assert data["speech"][0]["segmentId"] != "s300"
        assert result["frames"] == [] and result["speaker"] == ""
        assert result["status"] == "uncertain" and len(result["alternatives"]) == 2
        assert result["knowledge"] == "Подозрение, не знание до признания."
        chat.return_value = _reply(sceneIds=[4])
        with pytest.raises(ServerError, match="ссылки"):
            generate_recheck(
                project,
                story,
                speech,
                "e2",
                "Когда?",
                False,
                target,
                analysis,
                narrative,
                continuity,
                Event(),
                Mock(),
            )
    target["baseUrl"] = "https://example.org/v1"
    with pytest.raises(ValueError, match="127.0.0.1"):
        generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Кто?",
            False,
            target,
            None,
            None,
            None,
            Event(),
            Mock(),
        )


# @verifies REQ-REV-003
@pytest.mark.parametrize("long_context", [False, True])
def test_unlinked_previous_phrase_in_epilogue(
    tmp_path: Path, long_context: bool
) -> None:
    project = create_project(tmp_path, Draft("Серия", 5))
    speech = _speech()
    speech["segments"] = [
        Segment(
            segmentId="s1", startMs=10, endMs=500, text="Мать и новорождённый дома."
        ),
        Segment(segmentId="s2", startMs=510, endMs=900, text="Им помогают соседи."),
    ]
    story = Dialogue(
        dialogueId="d",
        transcriptId="t",
        lines=[],
        events=[
            {"eventId": "e2", "text": "Соседи помогают семье.", "segmentIds": ["s2"]}
        ],
    )
    analysis = {
        "scenes": [
            {
                "title": "Ранее",
                "summary": "Семья в пути",
                "blocks": [{"eventIds": ["e1"]}],
            },
            {
                "title": "Эпилог",
                "summary": "Соседи помогают матери и ребёнку.",
                "blocks": [{"eventIds": ["e2"]}],
            },
        ]
    }
    correct = "Соседи помогают матери и ребёнку."
    wrong = "Соседи помогают родителям."
    prefix = "Описание предыстории. " * 500 if long_context else ""
    narrative = {
        "recap": [{"sceneIds": [2], "text": correct}],
        "threads": [
            {"sceneIds": [1], "title": "Дорога", "text": "Поездка."},
            {"sceneIds": [2], "title": "Семья", "text": prefix + wrong},
        ],
    }
    phase = {"status": "present", "text": "Поездка.", "sceneIds": [1], "segmentIds": []}
    continuity = {
        "histories": [],
        "arcs": [
            {
                "thread": 2,
                "setup": phase,
                "development": {
                    **phase,
                    "sceneIds": [2],
                    "status": "uncertain",
                    "text": "Кто помог?",
                },
                "outcome": {
                    **phase,
                    "sceneIds": [],
                    "segmentIds": ["s1"],
                    "status": "gap",
                    "text": "Кому помогают?",
                },
            }
        ],
    }
    with patch("backend.generation.recheck.connect") as connect:
        chat = connect.return_value.__enter__.return_value.chat
        chat.return_value = _reply(
            status="conflict",
            level="Сюжетная линия 2",
            correction=correct,
            answer="Им — матери и новорождённому.",
            actor="Соседи",
            segmentIds=["s1", "s2"],
        )
        result = generate_recheck(
            project,
            story,
            speech,
            "e2",
            "Кому помогают? Проверь вывод сюжетной линии.",
            False,
            None,
            analysis,
            narrative,
            continuity,
            Event(),
            Mock(),
        )
        chat.assert_called_once()
        system, user = chat.call_args.args[0]["messages"]
        assert (
            len((system["content"] + user["content"]).encode()) + 512
            <= _Budget().available
        )
        data = json.loads(user["content"])
        assert data["speech"] == speech["segments"]
        assert data["recap"] == [correct]
        (thread,) = data["threads"]
        assert thread["thread"] == 2 and thread["title"] == "Семья"
        assert thread["text"].endswith(wrong)
        assert ("…" in thread["text"]) == long_context
        assert [(a["thread"], a["stage"], a["text"]) for a in data["arcs"]] == [
            (2, "development", "Кто помог?"),
            (2, "outcome", "Кому помогают?"),
        ]
        assert result["level"] == "Сюжетная линия 2" and result["correction"] == correct
        assert result["actor"] == "Соседи" and result["segmentIds"] == ["s1", "s2"]
        assert (result["startMs"], result["endMs"]) == (510, 900)
